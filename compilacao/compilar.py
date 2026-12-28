"""Compila o paper em compilacao/saida/paper.pdf.

python compilacao/compilar.py             compila uma vez
python compilacao/compilar.py --observar  recompila sempre que um arquivo é salvo
"""
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
PAPER = AQUI.parent / "6b1185313da113f54c25454e" / "88_Annual_LaTeX"
SAIDA = AQUI / "saida"


def compilar():
    """Roda o Tectonic e devolve o código de saída."""
    SAIDA.mkdir(exist_ok=True)
    comando = [
        str(AQUI / "tectonic.exe"), "--keep-logs", "--outdir", str(SAIDA),
        "-Z", f"search-path={PAPER}", str(AQUI / "paper.tex"),
    ]
    inicio = time.time()
    processo = subprocess.run(comando, capture_output=True, text=True, encoding="utf-8", errors="replace")
    for linha in processo.stderr.splitlines():
        if linha.startswith(("error", "warning")):
            print(linha)
    log = SAIDA / "paper.log"
    if processo.returncode == 0 and log.exists():
        for linha in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if "undefined" in linha or linha.startswith("Output written"):
                print(linha)
    situacao = "PDF atualizado" if processo.returncode == 0 else "ERRO: o PDF não foi atualizado"
    print(f"{time.strftime('%H:%M:%S')} {situacao} ({time.time() - inicio:.0f} s)", flush=True)
    return processo.returncode


def estado():
    """Datas de modificação dos arquivos do paper."""
    datas = {}
    for padrao in ("*.tex", "*.bib", "sections/*.tex", "figures/*"):
        for arquivo in PAPER.glob(padrao):
            try:
                datas[arquivo] = arquivo.stat().st_mtime
            except FileNotFoundError:
                continue
    return datas


def observar():
    """Compila e repete a cada arquivo salvo, até Ctrl+C."""
    anterior = estado()
    compilar()
    print("Observando o paper. Ctrl+C para parar.", flush=True)
    while True:
        time.sleep(1)
        atual = estado()
        if atual != anterior:
            anterior = atual
            compilar()


if __name__ == "__main__":
    if "--observar" in sys.argv:
        try:
            observar()
        except KeyboardInterrupt:
            sys.exit(0)
    sys.exit(compilar())
