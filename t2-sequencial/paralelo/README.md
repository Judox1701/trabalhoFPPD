# T2: versão paralela

O trabalho divide A por blocos contíguos de linhas. O rank 0 gera A e B, envia B inteira
a cada trabalhador e envia a cada um o seu bloco de linhas de A. Cada processo calcula
seu bloco de C e envia o bloco de volta ao rank 0.

```bash
source /caminho/setup.sh
go mod tidy
go build -o paralelo .
mpirun -np 4 ./paralelo
mpirun -np 4 ./paralelo -n 500
```

As execuções medidas usam `-n 5000` e são submetidas com `sbatch`.

Exemplo de ambiente no LAD:

```bash
git clone https://github.com/mvneves/lad-go-mpi.git
cd lad-go-mpi
source setup.sh
export PKG_CONFIG_PATH=/LADAPPs/OpenMPI/openmpi-4.1.1/lib/pkgconfig
```
