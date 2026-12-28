# Contexto para o Claude: paper curto do EAGE

## O que é

**Paper:** resumo expandido de 4 páginas para o EAGE Annual, escrito em inglês.

**Comparação única:** PASDNet de Yang et al. (2025, Geophysics 90(3) R113–R125), treinado como no artigo, contra o mesmo PASDNet com a nossa estratégia, "misto + simetria". Visão geral em `README.md`. Números e ressalvas em `resultados/resultados.md`. O que escrever, o cronograma (27/12 a 05/01), as leituras e a teoria estão em `guia/guia_paper.md`.

**Pasta autocontida.** Esta pasta foi extraída do repositório `../Seismic-Deconvolution`, que tem as outras análises: Chai 2021, U-Net+FiLM, PASDNet-DA, PINN, wavelet regional e amarração de poços. Não importe nada de lá. Só `codigo/exportar.py` usa o repositório, e ele já foi rodado.

## Fatos que costumam ser confundidos

**O Yang não prediz a wavelet.**

- Ele calcula uma única wavelet estatística (espectro médio, fase zero, cerca de 43 Hz).
- O banco dele tem essa wavelet e 16 dilatações (nominais de 20 a 50 Hz, médias de 24 a 48 Hz): uma só forma.
- Na aplicação, a rede recebe só a sísmica.

**A MLP colorida roda uma vez, antes do treino.**

- Entrada: 3.500 traços do Marlim, de 1.900 a 4.300 ms (601 amostras), em 32 regiões k-means.
- Corte: topo com 300 amostras e base com 301.
- Cada trecho é centrado em 512 zeros, e a MLP dá uma wavelet de 129 amostras por trecho.
- Resultado: a média por região e metade dá 64 wavelets locais. Com a wavelet média e as 16 dilatações dela, o nosso banco tem 81 wavelets.

**Na aplicação, nem a MLP nem wavelet nenhuma entram.** O PASDNet recebe o traço inteiro (601 amostras, completado até 608) e faz 4 passagens por causa da simetria.

**Nos dois bancos, cada traço de treino tem uma só wavelet, estacionária.** Não afirme que a rede aprende a não estacionariedade.

**Marmousi:**

- 1.024 traços × 512 amostras (560 a 2.604 ms);
- os primeiros 921 traços treinam e os últimos 103 testam;
- 30.000 sintéticos por receita (15.000 + 15.000 na misto); o aumento de dados triplica para 90.000 por época;
- 70 épocas.

## O que não afirmar no paper

- **Ganho significativo de banda cheia no campo:** o intervalo cruza o zero e o ganho depende do 6-BRSA-817.
- **Ganho de resolução:** o teste em cunha satura a 4 ms.
- **Que a rede supera a sísmica em 5–15 Hz:** ela fica abaixo no 9-MLL-33D e, sem o 6-817, abaixo na média.
- **Testes de hipótese:** nunca cite teste t de Welch nem valores-p; use os intervalos de 90% do bootstrap.
- **Que todo o ganho vem das wavelets:** cerca de metade, no Marmousi, vem da simetria.

## Convenções

**Código:**

- Python simples e explícito, sem comentários no meio do código e sem abstrações desnecessárias. Docstrings são permitidas.
- Rode a partir da raiz, com `C:/ProgramData/anaconda3/envs/torch/python.exe` e `PYTHONIOENCODING=utf-8`.
- Não instale pacotes no ambiente. Os PDFs saem pelo Chrome headless (`guia/gerar_guia.py`).

**Figuras:**

- As do paper vão em inglês. As didáticas podem ser em português.
- Paleta: Yang/PASDNet em azul `#2a78d6`, nossa em amarelo `#eda100`, verdade em tinta `#0b0b0b`, texto secundário `#52514e` e grade `#e4e3df`.
- Sem eixo duplo e sempre com legenda. O texto fica em tinta ou cinza, nunca na cor da série.

**Fluxo de trabalho:**

- Não execute nem edite notebooks sem pedido explícito.
- Antes de mudar um número no guia, confira em `resultados/`.
