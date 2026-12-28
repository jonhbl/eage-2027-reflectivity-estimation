# Resumo do PASDNet e do PASDNet-DA (2025)

Yang, Y., Wang, Z., Liu, N., Zhang, Y., Liu, R., & Gao, J. (2025). *Seismic resolution enhancement using physics-assisted seismic deconvolution network and domain adaptation*. Geophysics, 90(3), R113-R125.

As seções 1 a 6 descrevem **o que está no artigo**. As seções 7 e 8 dizem **o que adaptamos** e **o que muda em relação ao Yang anterior**.

---

## 1. Ideia central

Redes supervisionadas precisam de refletividade conhecida, que quase não existe em dado de campo. A solução do artigo tem duas etapas:

1. **PASDNet:** treinar com sintéticos, onde a refletividade é conhecida, com a física da convolução na função de custo.
2. **PASDNet-DA:** ajustar parte da rede para que sintético e campo produzam ativações parecidas. Essa é a adaptação de domínio (DA), e ela não usa rótulos de campo.

---

## 2. Arquitetura

U-Net 1D, aplicada **traço a traço**.

| Parte | O que tem |
| --- | --- |
| Entrada | Convolução 3 × 1 |
| Encoder | Blocos com duas sequências de convolução 3 × 1, BatchNorm e ReLU; max pooling de passo 2 |
| Decoder | Up-convolução, concatenação com o encoder e bloco igual ao do encoder |
| Saída | Convolução 1 × 1, que gera a refletividade |

O artigo não informa o número de filtros.

---

## 3. Módulo físico: onde a wavelet entra

O módulo direto $\Phi$ não tem pesos treináveis. Ele convolve a refletividade predita com a wavelet conhecida:

$$\Phi(r) = a * r$$

Função de custo do PASDNet (Equação 5):

$$\mathcal{L}_{PASDNet} = \underbrace{\|y - \Phi(\Psi_\theta(y))\|_2^2}_{\text{física}} + \lambda_1 \underbrace{\|\Psi_\theta(y) - \tilde r\|_2^2}_{\text{rótulo sintético}} + \lambda_2 \underbrace{\|\Psi_\theta(y)\|_1}_{\text{esparsidade}}$$

| Termo | Papel |
| --- | --- |
| Física | A refletividade tem que reproduzir a sísmica |
| Rótulo | A refletividade tem que ser a correta, no sintético |
| Esparsidade | Poucas reflexões fortes, nas interfaces |

---

## 4. Adaptação de domínio com a divergência de Jeffrey

1. O **encoder** mantém os pesos aprendidos no sintético.
2. Um traço sintético e um de campo passam pela mesma rede.
3. Em cada camada do **decoder**, exceto a última, as ativações viram distribuições que somam 1: $P$ (sintético) e $Q$ (campo).
4. A divergência de Jeffrey mede a diferença entre elas (Equação 6):

$$D(P, Q) = \frac{1}{N}\left(\sum_i p_i \log\frac{p_i}{q_i} + \sum_i q_i \log\frac{q_i}{p_i}\right)$$

5. Só o decoder é atualizado, com o custo (Equação 7):

$$\mathcal{L}_{DA} = \|\Psi(y_{syn}) - \tilde r_{syn}\|_2^2 + \lambda_3 D(y_{syn}, y_{real})$$

A divergência é zero quando $P = Q$ e é simétrica: $D(P,Q) = D(Q,P)$.

**Atenção:** a Equação 7 não tem termo físico. Na adaptação, nada exige que a refletividade de campo reproduza a sísmica de campo.

---

## 5. Treinamento no artigo

| Item | Valor |
| --- | --- |
| Refletividade | Marmousi II, 1024 traços × 551 amostras |
| Wavelets | Wavelet estatística do campo, dilatada para 20 a 50 Hz, de 2 em 2 Hz (Apêndice A) |
| Ruído | Gaussiano de banda limitada, 0 a 20 dB |
| Aumento de dados | Inversão de polaridade e inversão horizontal |
| Pré-treino | 30.000 traços de treino e 1.000 de validação; ~70 épocas |
| Adaptação | 3.500 traços de campo e 1.500 sintéticos; ~75 épocas |
| $\lambda_1$, $\lambda_2$ | Busca em grade; valores não informados |
| $\lambda_3$ | Ajuste de hiperparâmetros; valor não informado |

---

## 6. Premissas e limitações

**Premissas do artigo:**
- A wavelet é conhecida, estacionária e de fase zero.
- O sintético do Marmousi II é parecido o bastante com o campo para a adaptação funcionar.

**Nossa leitura:**
- Ativações parecidas não garantem refletividade correta. A divergência compara distribuições, não a resposta.
- Cada traço é tratado sozinho, sem continuidade lateral explícita.
- No artigo, a comparação com os poços usa a refletividade **filtrada** por uma Ricker de 45 Hz (r de 0,55 a 0,80). Isso não é comparável com a nossa métrica, que usa a refletividade sem filtro.
- O texto diz 3.100 traços de pré-treino em um trecho e 31.000 em outro. Usamos 31.000 (30.000 + 1.000), o valor detalhado na seção de pré-treino.

---

## 7. O que é do artigo e o que é nosso

### Adaptado de propósito

| Item | Artigo | Nosso código |
| --- | --- | --- |
| Wavelet | Estatística, do campo deles | **Wavelet média da Lorena** (129 amostras, 512 ms). Ela gera os sintéticos e entra em $\Phi$ |
| Conjunto de wavelets | Dilatadas de 20 a 50 Hz | As mesmas 16 frequências nominais, mais a própria wavelet média. A frequência média que resulta vai de 26 a 48 Hz |
| Frequência da wavelet | Pico do espectro | Frequência média do espectro: a wavelet média tem dois picos quase iguais (~30 e ~59 Hz), e o pico saltava entre eles |
| Amostragem | 1 ms no campo | 4 ms; Marmousi II convertido de profundidade para tempo |
| Traços de campo | Parte contígua do volume | 3.500 traços sorteados no volume do Marlim, a mais de 500 m dos poços |
| Validação sintética | Traços sorteados | Bloco separado do Marmousi II, para não validar com vizinhos dos traços de treino |

### Decidido por nós, porque o artigo é omisso ou ambíguo

| Ponto | Nossa escolha |
| --- | --- |
| Filtros por nível | 16, 32, 64, 128 e 256, com 4 reduções de resolução (contadas na Figura 2). O dobro de filtros deu o mesmo erro na validação sintética |
| $\lambda_1$, $\lambda_2$, $\lambda_3$ | 10, 1e-4 e 10, pelo menor erro na validação sintética. **Os poços não foram usados nessa escolha** |
| Normas das Equações 5 e 7 | Médias, e não somas |
| Ativações de cada domínio | Média do lote antes de normalizar: os traços sintéticos e de campo não são pares, então compará-los um a um não faz sentido |
| Otimizador | Adam, 1e-3 no pré-treino e 1e-4 na adaptação, lote de 128 |
| BatchNorm na adaptação | Encoder com as estatísticas do sintético; decoder com as dos dois domínios |
| Escala do campo | Dividido pelo máximo dos 3.500 traços sorteados |

---

## 8. Diferenças em relação ao Yang anterior (2026)

São autores e métodos diferentes, apesar do sobrenome em comum.

| | Yang anterior (Liuqing Yang, 2026) | PASDNet-DA (Yang Yang, 2025) |
| --- | --- | --- |
| Entrada | Patch 2D de 128 × 128 | Um traço |
| Rede | U-Net 2D com ViT e atenção (6,9 M de parâmetros) | U-Net 1D simples (0,7 M no nosso código) |
| Rótulo | Nenhum | Sintético |
| Dado de campo no treino | A própria seção | 3.500 traços do volume, sem rótulo |
| Onde a wavelet entra | Custo, sobre a sísmica de campo | Geração dos sintéticos e custo do pré-treino |
| Continuidade lateral | Variação total no custo e patch 2D | Nenhuma |
| Outra seção | Pode exigir novo treino | Aplicação direta no volume |

Dos dois, o PASDNet-DA é o mais parecido com a nossa U-Net+FiLM: U-Net 1D, por traço, com sintéticos. As diferenças principais são a FiLM, que informa a wavelet à rede, e a adaptação ao campo.

---

## 9. Resultado nos poços do Marlim

Correlação média com a refletividade dos quatro poços. PASDNet: média de três treinos.

| Método | Trecho perfilado | Janela de análise |
| --- | --- | --- |
| U-Net+FiLM (nossa) | 0,27 | 0,40 |
| PASDNet (sem adaptação) | 0,27 | 0,30 |
| PASDNet-DA | 0,23 | 0,30 |

**A janela de análise favorece a nossa técnica**, porque foi escolhida onde ela tem a maior correlação.

**A ordem no trecho perfilado depende do deslocamento aplicado aos poços:**

| Método | Amarração anterior | Sintético × sísmica | Melhor de cada método |
| --- | --- | --- | --- |
| U-Net+FiLM (nossa) | 0,27 | 0,18 | 0,27 |
| PASDNet (sem adaptação) | 0,27 | 0,26 | 0,29 |
| PASDNet-DA | 0,23 | 0,25 | 0,29 |

A amarração anterior foi escolhida com a participação da nossa técnica. A segunda regra usa só o poço e a sísmica.

**Leitura:**
- Nenhum dos dois métodos é claramente melhor nos poços. As diferenças são pequenas para quatro poços e mudam com a regra de deslocamento.
- **A adaptação não trouxe ganho consistente no Marlim.** A divergência de Jeffrey caiu cerca de 20 vezes, mas a correlação nos poços não melhorou de forma consistente, e a reconstrução da sísmica caiu de 0,89 para 0,70 (0,87 para 0,69 no teste das causas, com outros traços de campo). Na seção, refletores contínuos ficaram interrompidos.
- **Por que a adaptação não ajudou:** testamos as causas partindo dos mesmos modelos pré-treinados, com três sementes (`teste_causas_da.py`; resultados em `results/eage_pasdnet/ablacao_da.csv`):

| Variante | Reconstrução da sísmica de campo | r nos poços (amarração anterior) |
| --- | --- | --- |
| PASDNet, sem adaptação | 0,87 | 0,27 |
| Só retreinar o decoder, sem Jeffrey | 0,63 | 0,17 |
| DA do artigo (com Jeffrey) | 0,69 | 0,22 |
| DA + termo físico no campo | 0,90 | 0,25 |
| PASDNet, campo ×2 / ×4 / ×8 | 0,89 / 0,92 / 0,94 | 0,31 / 0,30 / 0,30 |

  - **Retreinar o decoder com 1.500 sintéticos já causa a maior parte da perda**, mesmo sem a divergência. A divergência de Jeffrey recupera uma parte (0,63 para 0,69), mas não chega ao PASDNet sem adaptação.
  - **O termo físico no campo recupera a reconstrução** (0,90), mas não melhora a correlação com os poços. Reproduzir a sísmica não garante uma refletividade melhor.
  - **A amplitude parece importar:** o campo é mais fraco que o sintético, e multiplicá-lo na entrada subiu a reconstrução a 0,94 e a correlação nos poços de 0,27 para cerca de 0,30. A variação entre sementes é de cerca de 0,03, então esse ganho é **sugestivo, não conclusivo**. Os ganhos 2, 4 e 8 foram testados olhando os poços.
  - Transfer learning com poços (piloto, 200 passos, leave-one-well-out): a correlação no poço de teste **caiu** (0,28 para 0,26 com o melhor deslocamento) e nos poços de treino chegou a 0,83, sinal de sobreajuste com ~500 amostras por poço. Não foi ajustado; é um piloto.
- Isso vale para a nossa implementação, com os hiperparâmetros da seção 7, e não invalida o resultado do artigo nos dados deles.

---

## 10. Onde está no código

- [pasdnet.py](pasdnet.py): rede, módulo físico (`convolve_wavelet`), custos, divergência (`jeffrey_divergence`), pré-treino (`pretrain`) e adaptação (`adapt`).
- [data.py](data.py): Marmousi II, conjunto de wavelets a partir da **wavelet média da Lorena** (`wavelet_set`) e traços de campo.
- [train_pasdnet.py](train_pasdnet.py): treino completo, com três sementes.
- [validacao.py](validacao.py): amarração e métricas nos poços.
- [teste_causas_da.py](teste_causas_da.py): teste das causas da adaptação e piloto de transfer learning com poços (`python teste_causas_da.py 75 3`).
- [teste_marlim_pasdnet.ipynb](teste_marlim_pasdnet.ipynb): teste no Marlim.
- [Comparação com a nossa técnica](../comparacao_nossa_tecnica_vs_pasdnet_2025.ipynb).
