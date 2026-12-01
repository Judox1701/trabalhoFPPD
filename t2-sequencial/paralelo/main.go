// Multiplicação de matrizes: versão paralela com MPI.
package main

import (
	"flag"
	"fmt"
	"math/rand"
	"os"
	"time"

	mpi "github.com/mvneves/gompi"
)

// Semente fixa: as duas versões geram as mesmas matrizes.
const semente = 42

func main() {
	nArg := flag.Int("n", 5000, "dimensão das matrizes")
	flag.Parse()

	mpi.Init()
	defer mpi.Finalize()

	world := mpi.NewComm(true)
	rank := world.GetRank()
	size := world.GetSize()

	n := *nArg
	if rank == 0 {
		for dest := 1; dest < size; dest++ {
			world.Send([]int{n}, dest, 10)
		}
	} else {
		receivedN := make([]int, 1)
		world.Recv(&receivedN, 0, 10)
		n = receivedN[0]
	}

	host, _ := os.Hostname()
	if rank == 0 {
		fmt.Printf("Paralelo: N=%d, processos=%d, host=%s\n", n, size, host)
	} else {
		fmt.Printf("Paralelo: rank=%d, host=%s, processos=%d\n", rank, host, size)
	}

	inicioGlobal := mpi.WTime()
	var A, B []float64
	var tGeracao float64

	if rank == 0 {
		inicioGeracao := time.Now()
		A, B = geraMatrizes(n)
		tGeracao = time.Since(inicioGeracao).Seconds()
	}

	base := n / size
	resto := n % size
	linhas := base
	if rank < resto {
		linhas++
	}
	inicioLinha := rank*base + min(rank, resto)
	fimLinha := inicioLinha + linhas

	inicioDistribuicao := mpi.WTime()

	var localA []float64
	if rank == 0 {
		localA = A[inicioLinha*n : fimLinha*n]
		for dest := 1; dest < size; dest++ {
			destLinhas := base
			if dest < resto {
				destLinhas++
			}
			destInicio := dest*base + min(dest, resto)
			destFim := destInicio + destLinhas

			world.Send(B, dest, 11)
			world.Send(A[destInicio*n:destFim*n], dest, 12)
		}
	} else {
		B = make([]float64, n*n)
		world.Recv(&B, 0, 11)
		localA = make([]float64, linhas*n)
		world.Recv(&localA, 0, 12)
	}

	tDistribuicao := mpi.WTime() - inicioDistribuicao

	world.Barrier()

	localC := make([]float64, linhas*n)
	inicioCalculo := mpi.WTime()
	multiplica(localA, B, localC, n)
	tCalculo := mpi.WTime() - inicioCalculo

	world.Barrier()

	inicioColeta := mpi.WTime()
	C := make([]float64, n*n)
	if rank == 0 {
		copy(C[inicioLinha*n:fimLinha*n], localC)
		for src := 1; src < size; src++ {
			srcLinhas := base
			if src < resto {
				srcLinhas++
			}
			srcInicio := src*base + min(src, resto)
			srcFim := srcInicio + srcLinhas

			parte := make([]float64, (srcFim-srcInicio)*n)
			world.Recv(&parte, src, 13)
			copy(C[srcInicio*n:srcFim*n], parte)
		}
	} else {
		world.Send(localC, 0, 13)
	}
	tColeta := mpi.WTime() - inicioColeta

	tTotal := mpi.WTime() - inicioGlobal
	valoresTempo := []float64{tTotal, tGeracao, tDistribuicao, tCalculo, tColeta}

	if rank == 0 {
		maxTotal := tTotal
		maxGeracao := tGeracao
		maxDistribuicao := tDistribuicao
		maxCalculo := tCalculo
		maxColeta := tColeta

		for src := 1; src < size; src++ {
			tempos := make([]float64, 5)
			world.Recv(&tempos, src, 14)
			if tempos[0] > maxTotal {
				maxTotal = tempos[0]
			}
			if tempos[1] > maxGeracao {
				maxGeracao = tempos[1]
			}
			if tempos[2] > maxDistribuicao {
				maxDistribuicao = tempos[2]
			}
			if tempos[3] > maxCalculo {
				maxCalculo = tempos[3]
			}
			if tempos[4] > maxColeta {
				maxColeta = tempos[4]
			}
			fmt.Printf("Tempo de cálculo rank %d: %.3f s\n", src, tempos[3])
		}

		fmt.Printf("Tempo de geração:       %.3f s\n", maxGeracao)
		fmt.Printf("Tempo de distribuição:  %.3f s\n", maxDistribuicao)
		fmt.Printf("Tempo de cálculo:       %.3f s\n", maxCalculo)
		fmt.Printf("Tempo de coleta:        %.3f s\n", maxColeta)
		fmt.Printf("Tempo de cálculo rank 0: %.3f s\n", tCalculo)
		fmt.Printf("Tempo total:            %.3f s\n", maxTotal)
		verifica(C, n)
	} else {
		world.Send(valoresTempo, 0, 14)
	}
}

// geraMatrizes devolve as matrizes A e B, de dimensão n×n, guardadas em
// slices unidimensionais linha a linha: o elemento [i][j] fica na posição i*n + j.
func geraMatrizes(n int) (A, B []float64) {
	rng := rand.New(rand.NewSource(semente))
	A = make([]float64, n*n)
	B = make([]float64, n*n)
	for i := range A {
		A[i] = rng.Float64()
	}
	for i := range B {
		B[i] = rng.Float64()
	}
	return A, B
}

// multiplica calcula C = A × B para um bloco de linhas de A.
// A e C têm o mesmo número de linhas (len(A)/n); B é a matriz n×n inteira.
//
// Os laços estão na ordem i-k-j: o laço interno percorre uma linha de B e
// uma linha de C, posições contíguas na memória, o que aproveita a cache.
func multiplica(A, B, C []float64, n int) {
	linhas := len(A) / n
	for i := 0; i < linhas; i++ {
		ci := C[i*n : (i+1)*n]
		for j := range ci {
			ci[j] = 0
		}
		for k := 0; k < n; k++ {
			a := A[i*n+k]
			bk := B[k*n : (k+1)*n]
			for j := range ci {
				ci[j] += a * bk[j]
			}
		}
	}
}

// verifica imprime os quatro cantos de C e a soma de todos os elementos.
// A saída deve ser idêntica nas versões sequencial e paralela.
func verifica(C []float64, n int) {
	fmt.Println("Verificação:")
	fmt.Printf("  C[0][0]     = %.15f\n", C[0])
	fmt.Printf("  C[0][N-1]   = %.15f\n", C[n-1])
	fmt.Printf("  C[N-1][0]   = %.15f\n", C[(n-1)*n])
	fmt.Printf("  C[N-1][N-1] = %.15f\n", C[(n-1)*n+n-1])
	soma := 0.0
	for _, v := range C {
		soma += v
	}
	fmt.Printf("  Checksum    = %.15f\n", soma)
}
