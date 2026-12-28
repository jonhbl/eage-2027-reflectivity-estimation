# Resultados do paper: PASDNet do Yang × nossa estratégia (misto + simetria)

**PASDNet do Yang:** treinado como no artigo (Yang et al., 2025). Usa uma única wavelet estatística do Marlim (43 Hz, fase zero), as 16 dilatações dela (20 a 50 Hz nominais) e a refletividade do Marmousi II (branca).

**Nossa estratégia:** a mesma rede, com o mesmo custo e as mesmas épocas, mas com duas mudanças.

- **Receita mista de treino:** metade dos traços segue a receita do Yang. A outra metade usa o nosso banco de 81 wavelets, montado com a MLP colorida, e a refletividade azul.
- **Inferência simétrica:** média sobre a troca de polaridade e a inversão do tempo, com 4 passagens.

Cada rede tem 3 sementes.

## A. Reproduzido por esta pasta

Rodado com `codigo/marmousi.py` e `codigo/pocos.py` sobre os pesos congelados. Os números são idênticos aos do repositório original (`EAGE/melhorias_lorena`, seções 3.3, 3.4 e 3.10).

### Tab. 1: Marmousi II, bloco fora do treino

A métrica é o r médio, com ruído de 5, 10 e 20 dB, 10 realizações e 3 sementes. O arquivo é [marmousi_intervalos.csv](marmousi_intervalos.csv).

| Wavelet do teste | Yang | Yang + simetria (ablação) | Nossa | Diferença (90%) |
|---|---|---|---|---|
| estatística, 43 Hz (a do Yang) | 0,924 | 0,935 | 0,945 | +0,021 (0,021 a 0,022) |
| MLP, 34 Hz | 0,912 | 0,924 | 0,934 | +0,022 (0,021 a 0,024) |
| variável, 48 a 32 Hz | 0,922 | 0,933 | 0,943 | +0,022 (0,021 a 0,022) |
| variável, 43 a 26 Hz | 0,919 | 0,930 | 0,940 | +0,021 (0,020 a 0,022) |
| **todas** | **0,919** | **0,930** | **0,941** | **+0,022 (0,021 a 0,023)** |

- A nossa vence nos 12 cenários (4 wavelets × 3 ruídos).
- Cerca de metade do ganho vem da simetria.

### Tab. 2: Marlim, 4 poços cegos

O valor é a média das 3 sementes. O arquivo é [pocos.csv](pocos.csv).

| Poço | r, Yang | r, nossa | r filtrado, Yang | r filtrado, nossa | 5–15 Hz, sísmica | 5–15 Hz, Yang | 5–15 Hz, nossa |
|---|---|---|---|---|---|---|---|
| 1-BRSA-15 | 0,362 | 0,326 | 0,470 | 0,458 | 0,686 | 0,728 | 0,772 |
| 6-BRSA-817 | 0,516 | 0,633 | 0,455 | 0,622 | 0,165 | 0,254 | 0,475 |
| 4-MLL-4 | 0,251 | 0,247 | 0,535 | 0,564 | 0,395 | 0,364 | 0,407 |
| 9-MLL-33D | 0,162 | 0,201 | 0,333 | 0,337 | 0,547 | −0,065 | 0,337 |
| **média** | **0,323** | **0,352** | **0,448** | **0,495** | **0,448** | **0,320** | **0,498** |

**Diferença da nossa para o Yang.** O intervalo de 90% vem do bootstrap circular em blocos de 100 ms. O arquivo é [pocos_intervalos.csv](pocos_intervalos.csv).

| Métrica | 4 poços | Sem o 6-817 (sem sônico) |
|---|---|---|
| r | +0,029 (−0,017 a +0,053) | 0,000 (−0,024 a +0,024) |
| r filtrado (Ricker 45 Hz) | +0,047 (−0,003 a +0,067) | +0,007 (−0,010 a +0,019) |
| r 5–15 Hz | +0,177 (+0,103 a +0,224) | +0,163 (+0,091 a +0,229) |
| r, só a simetria no Yang | +0,020 (+0,004 a +0,029) | +0,019 (+0,005 a +0,029) |

**PASDNet-DA (método final do Yang para o campo).** Os pesos congelados, `modelos/yang_da_seed*.pt`, partem dos mesmos pesos do PASDNet. Só o decoder foi reajustado, com 3.500 traços do Marlim sem rótulo e 1.500 sintéticos, por 75 épocas.

| Poço | r | r filtrado | r 5–15 Hz |
|---|---|---|---|
| 1-BRSA-15 | 0,346 | 0,442 | 0,642 |
| 6-BRSA-817 | 0,458 | 0,445 | 0,207 |
| 4-MLL-4 | 0,118 | 0,451 | 0,159 |
| 9-MLL-33D | 0,135 | 0,269 | −0,177 |
| **média** | **0,264** | **0,402** | **0,208** |

| Diferença (90%) | r | r filtrado | r 5–15 Hz |
|---|---|---|---|
| PASDNet-DA − PASDNet, 4 poços | −0,058 (−0,088 a −0,026) | −0,046 (−0,087 a −0,018) | −0,113 (−0,175 a −0,079) |
| nossa − PASDNet-DA, 4 poços | +0,088 (+0,029 a +0,127) | +0,093 (+0,043 a +0,135) | +0,290 (+0,213 a +0,370) |
| nossa − PASDNet-DA, sem o 6-817 | +0,059 (+0,011 a +0,110) | +0,066 (+0,019 a +0,109) | +0,297 (+0,225 a +0,408) |

- O PASDNet-DA fica abaixo do PASDNet nos 4 poços e nas 3 métricas. A referência principal do paper continua sendo o PASDNet, a versão mais forte do Yang aqui.
- **Conferência:** o retreino com `codigo/adaptar.py` dá as médias 0,257, 0,388 e 0,208. A diferença é esperada: os sorteios dos traços de campo e dos lotes são outros.
- **Limite:** vale para a nossa implementação. O artigo não informa λ3; usamos 10, escolhido no sintético e não nos poços.

**Leitura:**

- O ganho que se sustenta sem o 6-817 está na baixa frequência e na simetria.
- No r de banda cheia, o ganho médio depende do 6-817. A nossa perde no 1-BRSA-15, e a perda vem da banda acima de 50 Hz, onde a sísmica não tem sinal.
- **Em 5–15 Hz, o Yang fica abaixo da própria sísmica (0,320 contra 0,448).** A nossa recupera boa parte dessa perda, mas não toda:
  - fica acima da sísmica na média dos 4 poços (0,498);
  - fica abaixo dela no 9-MLL-33D (0,337 contra 0,547);
  - sem o 6-817, também fica abaixo na média (0,505 contra 0,543).
- O desvio entre sementes no r de campo é 0,003 na nossa e 0,018 no Yang.

## B. Números do repositório original citados no paper, não reproduzidos aqui

A origem é `Seismic-Deconvolution/EAGE/melhorias_lorena/resultados.md`, com a seção entre parênteses.

**MLP colorida, viés de frequência no sintético (seção 2).** O teste usa o bloco de Marmousi reservado, as 64 wavelets locais como verdade, 10 dB e janelas de 300 amostras.

| Estimador | erro de freq. com β = 0 | β = 0,5 | β = 1 | correlação de forma com β = 1 |
|---|---|---|---|---|
| estatística (Yang) | −0,4 Hz | +2,5 Hz | +4,9 Hz | 0,956 |
| MLP original | −0,9 Hz | +2,5 Hz | +5,1 Hz | 0,953 |
| MLP retreinada branca (controle) | 0,0 Hz | +3,0 Hz | +5,6 Hz | 0,958 |
| **MLP colorida** | −4,0 Hz | −0,8 Hz | **+1,9 Hz** | **0,988** |

**Amarração da wavelet média do levantamento (seção 1).** A métrica é o r do sintético do poço com a sísmica, na média dos 4 poços:

- estatística única do Yang: 0,424;
- MLP original: 0,485;
- MLP colorida: 0,516;
- wavelets locais de qualquer estimador: cerca de 0,58;
- wavelet amarrada no próprio poço (limite): 0,765.

**Frequência da wavelet no tempo (seção 1).** O cálculo usa 3.500 traços e janelas de 256 amostras, centradas em 2.412, 2.872, 3.332 e 3.792 ms:

- MLP colorida: 42,8, 37,0, 30,8 e 25,7 Hz;
- MLP original: 46,5, 40,8, 33,9 e 28,3 Hz;
- estatística: 43,2 Hz em todas.

**Refletividade dos poços (seção 2).** A inclinação espectral β é +0,60 no 1-15, +0,19 no 4-4 e +0,85 no 9-33D, ou seja, azul.

**Por que misturar, e não usar só a receita B (seções 3.2 e 3.8).** As linhas são diferenças para o Yang no sintético realista, com 30 realizações:

| | misto + simetria | só a receita B (mlp_cor) + simetria |
|---|---|---|
| sintético, refletividade dos poços (azul) | +0,065 (12/12) | +0,082 (12/12) |
| sintético, Overthrust (branco) | +0,009 (9/12) | −0,032 (0/12) |
| campo, r | 0,352 | 0,346 |
| campo, r filtrado | 0,495 | 0,480 |
| desvio entre sementes no campo | 0,003 | 0,013 |

**Só o banco, com refletividade branca (mlp_branca, seção 3.2).** Com simetria, a diferença para o Yang é +0,053 nos poços sintéticos e +0,012 no Overthrust: vence nos 24 cenários. É a evidência de que o ganho vem da forma das wavelets locais. A cor sozinha, com o banco do Yang, vence só 7 de 12; a frequência do campo sozinha, só 8 de 12.

**Teste em cunha (seção 3.7).** Com amostragem de 4 ms, o teste satura e não separa os métodos. Não serve como evidência de ganho de resolução.

## Ressalvas

- **Poucos poços:** são 4, de um só campo. O bootstrap reamostra dentro de cada poço, não entre poços.
- **O 6-BRSA-817 não tem perfil sônico.** O ganho de banda cheia depende dele. O de 5–15 Hz e o da simetria não dependem.
- **Escolhas feitas depois de ver o campo:**
  - a receita mista foi definida depois de ver no campo o resultado do conjunto Yang + mlp_cor;
  - a faixa de β (0,25 a 1) foi escolhida depois de medir os 4 poços. A versão com β de 0 a 1 dá quase o mesmo resultado.
- **A wavelet de 34 Hz do teste no Marmousi** é a wavelet representativa da MLP original, a do paper U-Net+FiLM. Ela se parece com a wavelet média da MLP colorida, que está no nosso banco (34,9 Hz; correlação de 0,96), o que favorece a nossa nesse cenário. Com a wavelet de 43 Hz do Yang, que está no banco dele, a nossa também vence.
- **O PASDNet foi reimplementado por nós.** Os canais, de 16 a 256, são escolha nossa, porque o artigo não os informa.
- **Muitas variantes foram testadas.** As métricas fixadas antes dos resultados são o r de banda cheia e o r filtrado. A análise por banda é descritiva.
