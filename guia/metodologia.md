# Metodologia: resumo com todos os passos e equações

**Comparação do paper:** PASDNet puro de Yang et al. (2025) contra o mesmo PASDNet com a nossa estratégia. A rede, a função de custo, o número de traços e o número de épocas são iguais. Mudam só duas coisas: **os dados de treino** e **a inferência**.

| | Yang (referência) | Nossa |
|---|---|---|
| Wavelets de treino | 1 estatística e 16 dilatações dela (17) | metade dos traços: as 17 do Yang; metade: 81 da MLP colorida |
| Refletividade de treino | Marmousi II, quase branca | metade igual à do Yang; metade colorida (azul) |
| Rede, custo e épocas | U-Net 1D, Eq. (13), 70 épocas | iguais |
| Inferência | **1 passagem, sem simetria** | média de 4 passagens, Eq. (16) |

![Fluxograma: em azul, o que é do Yang; em amarelo, o que acrescentamos](../figuras/14_fluxograma.png)

**Notação:** $s$ é o traço sísmico, $r$ a refletividade, $\hat{r}$ a refletividade prevista, $w$ a wavelet, $n$ o ruído, $f_\theta$ a rede e $R$ a inversão do tempo. A amostragem é $\Delta t = 4$ ms em todos os dados.

## 1. Modelo direto

O traço é a refletividade convolvida com a wavelet, mais ruído. A refletividade vem da impedância $Z = \rho v$:

$$s(t) = w(t) \ast r(t) + n(t) \qquad (1)$$

$$r_k = \frac{Z_{k+1} - Z_k}{Z_{k+1} + Z_k} \approx \frac{1}{2}\,\Delta \ln Z_k \qquad (2)$$

A deconvolução é o problema inverso: obter $r$ a partir de $s$.

## 2. Referência: como o PASDNet do Yang é treinado

**Passo 1. Wavelet estatística.** É uma só, para o dado inteiro, de fase zero. O espectro dela é a média dos espectros de amplitude de 3.500 traços do Marlim ($h$ é a janela de Hann):

$$\hat{W}(f) = \frac{1}{N}\sum_{i=1}^{N} \left|\mathcal{F}[h\,s_i](f)\right|, \qquad w_{est} = \mathcal{F}^{-1}[\hat{W}] \qquad (3)$$

O espectro é suavizado em 5 amostras, e a wavelet é cortada em 129 amostras com outra janela de Hann. A frequência média dela é 43 Hz:

$$\bar{f} = \frac{\sum_f f\,|W(f)|}{\sum_f |W(f)|} \qquad (4)$$

**Passo 2. Dilatações (Apêndice A do artigo).** O eixo de frequência é distorcido para gerar a mesma forma em outras frequências, de 20 a 50 Hz, de 2 em 2 Hz:

$$Y(\omega) = X\left(2\arctan\left[a\,\tan\frac{\omega}{2}\right]\right), \qquad a = \frac{\tan(\pi f_0 \Delta t)}{\tan(\pi f \Delta t)} \qquad (5)$$

$X$ é o espectro da wavelet original, $f_0$ a frequência média dela, $f$ a frequência desejada e $\omega = 2\pi f \Delta t$. Cada wavelet é normalizada para pico 1. O banco do Yang fica com 17 wavelets.

**Passo 3. Traços sintéticos.** Cada traço usa uma refletividade do Marmousi II (os primeiros 921 dos 1.024 traços) e uma wavelet do banco, ambas sorteadas. O ruído gaussiano é filtrado pela mesma wavelet, e a S/N é sorteada de 0 a 20 dB:

$$s = w \ast r + g\,(w \ast \epsilon), \qquad g = \frac{\|w \ast r\|_2}{\|w \ast \epsilon\|_2}\,10^{-SNR/20}, \qquad \epsilon \sim N(0, 1) \qquad (6)$$

**Passo 4. Aumento de dados.** A cada par $(s, r)$ somam-se $(-s, -r)$ e $(Rs, Rr)$. São 30.000 traços, ou 90.000 por época com o aumento. Depois, $s$ e $r$ são divididos pelo máximo de $|s|$ no conjunto.

**Passo 5. Treino.** U-Net 1D com a função de custo da Eq. (13), na seção 5.

**Passo 6. Aplicação.** Uma passagem: $\hat{r} = f_\theta(s)$. Não há média sobre simetrias.

## 3. Nossa peça 1: wavelets locais da MLP colorida

**Por que não basta a wavelet estatística.** A Eq. (3) só recupera a wavelet se a refletividade for branca. A de campo é azul, com $|R(f)| \propto f^{\beta}$ e $\beta > 0$, e isso puxa a estimativa para frequências altas:

$$\hat{W}(f) = |W(f)|\,|R(f)| \propto |W(f)|\,f^{\beta} \qquad (7)$$

**Passo 1. Colorir a refletividade.** Um filtro de fase zero muda a cor e mantém a energia:

$$r_{\beta} = \frac{\|r\|_2}{\|q_{\beta}\|_2}\;q_{\beta}, \qquad q_{\beta} = \mathcal{F}^{-1}\left[\max(f,\,4\,\mathrm{Hz})^{\beta}\;\mathcal{F}[r]\right], \qquad \beta \sim U(0.25,\,1) \qquad (8)$$

**Passo 2. Retreinar a MLP de Santos et al. (2024).** A rede é a original: 512 entradas, camadas de 300, 300 e 200 neurônios com tanh e dropout de 0,1, e 512 saídas. Mudam os dados:

- **Refletividade:** metade em séries esparsas e metade em traços do Marmousi II e do Overthrust, todas coloridas pela Eq. (8).
- **Wavelets:** dois terços analíticas e um terço dilatações da estatística, de 15 a 60 Hz.
- **Ruído e janela:** 0 a 25 dB; trechos de 200 a 512 amostras com janela de Hann, centrados em 512 zeros.
- **Treino:** 126.000 exemplos, 40 épocas, Adam com taxa de 10⁻³ e decaimento cosseno.

A entrada é o trecho dividido pelo desvio-padrão. A perda é a log-cosh entre a wavelet prevista e a verdadeira:

$$\mathcal{L}_{MLP} = \frac{1}{M}\sum_{j=1}^{M} \ln\cosh(\hat{w}_j - w_j) \qquad (9)$$

No sintético com $\beta = 1$, o erro de frequência cai de +5,1 Hz (MLP original) para +1,9 Hz.

**Passo 3. Montar o banco local, uma única vez, antes do treino do PASDNet.**

1. Tomar 3.500 traços do Marlim a mais de 500 m dos poços, de 1.900 a 4.300 ms (601 amostras).
2. Agrupar os traços em 32 regiões, por k-means nas posições.
3. Cortar cada traço em topo (300 amostras) e base (301 amostras).
4. Estimar uma wavelet de 129 amostras por trecho com a MLP e tirar a média por região $k$ e metade $m$, com pico 1:

$$\bar{w}_{k,m} = \frac{1}{N_k}\sum_{i \in k} \mathrm{MLP}(s_{i,m}), \qquad k = 1, \ldots, 32, \quad m \in \{\mathrm{topo},\,\mathrm{base}\} \qquad (10)$$

São 64 wavelets locais. Com a wavelet média da MLP (34,9 Hz) e as 16 dilatações dela, Eq. (5), o nosso banco tem **81 wavelets**.

## 4. Nossa peça 2: receita mista de treino

- **Receita A (15.000 traços):** a do Yang, seção 2.
- **Receita B (15.000 traços):** as mesmas refletividades, coloridas pela Eq. (8) com 4 cópias por traço, convolvidas com o nosso banco de 81 wavelets.

$$p_{mix}(s, r) = \frac{1}{2}\,p_A(s, r) + \frac{1}{2}\,p_B(s, r) \qquad (11)$$

O ruído, o aumento e o total de 30.000 traços são os do Yang, então o custo de treino é o mesmo.

**Por que misturar.** Com perda quadrática, a rede ideal é a média a posteriori. Com a mistura, ela pondera as duas receitas pela probabilidade de cada uma explicar o traço:

$$E_{mix}[r \mid s] = \frac{p_A(s)\,E_A[r \mid s] + p_B(s)\,E_B[r \mid s]}{p_A(s) + p_B(s)} \qquad (12)$$

Em cada traço de treino, a wavelet é uma só, do topo à base. Por isso, não dizemos que a rede aprende a não estacionariedade.

## 5. Rede e função de custo (iguais nas duas técnicas)

**Rede.** U-Net 1D, traço a traço: 5 níveis com 16, 32, 64, 128 e 256 canais, convoluções de tamanho 3, normalização em lote, ReLU, max pooling de passo 2 e conexões de salto. São 680.833 parâmetros.

**Função de custo (Eq. 5 do artigo).** Os termos são o físico, o supervisionado e o de esparsidade. As normas são médias por amostra:

$$\mathcal{L} = \|w \ast \hat{r} - s\|_2^2 + \lambda_1\,\|\hat{r} - r\|_2^2 + \lambda_2\,\|\hat{r}\|_1, \qquad \lambda_1 = 10, \quad \lambda_2 = 10^{-4} \qquad (13)$$

O $w$ é a wavelet que gerou aquele traço. **Treino:** Adam, taxa de 10⁻³, lote de 128, 70 épocas, 3 sementes por técnica.

## 6. Nossa peça 3: inferência simétrica

**As simetrias.** Seja $D$ a deconvolução ideal. Ela é linear e, se a wavelet tem fase zero ($Rw = w$), comuta com a inversão do tempo:

$$D(-s) = -D(s), \qquad D(Rs) = R\,D(s) \qquad (14)$$

**A média.** Cada transformação $g$ do grupo é aplicada ao traço, a rede roda, e a saída é levada de volta por $\rho(g)^{-1}$:

$$\hat{r} = \frac{1}{|G|}\sum_{g \in G} \rho(g)^{-1} f_\theta(g\,s), \qquad G = \{I,\,-I,\,R,\,-R\} \qquad (15)$$

$$\hat{r} = \frac{1}{4}\left[f_\theta(s) - f_\theta(-s) + R\,f_\theta(Rs) - R\,f_\theta(-Rs)\right] \qquad (16)$$

O resultado respeita as duas simetrias exatamente. São 4 passagens e nenhum treino. No campo, a simetria do tempo é aproximada, porque a fase da wavelet não é exatamente zero.

## 7. Aplicação ao campo, passo a passo

1. Tomar o traço inteiro, de 1.900 a 4.300 ms (601 amostras).
2. Dividir pela escala do campo (a amplitude máxima de 3.500 traços).
3. Completar por reflexão até 608 amostras, múltiplo de 16.
4. Rodar a rede: uma passagem no Yang; quatro, pela Eq. (16), na nossa.
5. Cortar de volta em 601 amostras.

**Nem a MLP nem wavelet alguma entram nessa etapa.**

## 8. Avaliação

**Correlação** entre a previsão $x$ e a referência $y$:

$$r_{xy} = \frac{\sum_t (x_t - \bar{x})(y_t - \bar{y})}{\sqrt{\sum_t (x_t - \bar{x})^2\;\sum_t (y_t - \bar{y})^2}} \qquad (17)$$

**Marmousi II.** Os últimos 103 traços, fora do treino; 4 wavelets; ruído de 5, 10 e 20 dB; 10 realizações. Em duas das 4 wavelets, a frequência varia ao longo do traço (48 a 32 Hz e 43 a 26 Hz):

$$s(t) = \int w(t - \tau;\,\tau)\;r(\tau)\;d\tau + n(t) \qquad (18)$$

**Marlim.** 4 poços que não entram no treino. O deslocamento da amarração é o mesmo para todos os métodos. São três medidas:

- **r:** Eq. (17) direto contra a refletividade do poço.
- **r filtrado:** os dois sinais passam antes por uma Ricker de $f_c = 45$ Hz, Eq. (19).
- **r em 5–15 Hz:** os dois sinais passam por um passa-banda Butterworth de ordem 4, sem mudança de fase.

$$q(t) = \left(1 - 2\pi^2 f_c^2 t^2\right)\exp\left(-\pi^2 f_c^2 t^2\right) \qquad (19)$$

**Intervalos de 90%.** Bootstrap da diferença entre as técnicas, com 4.000 sorteios: blocos circulares de 100 ms em cada poço e, no Marmousi, grupos de 10 traços vizinhos. Não usamos valores-p.

## 9. O que é "Yang + simetria" nos resultados

**Não é a técnica do Yang.** É uma ablação: pegamos a rede dele, já treinada, e aplicamos a nossa Eq. (16). Ela só responde quanto do nosso ganho vem da simetria e quanto vem dos dados de treino.

| r médio | Yang puro | Yang + nossa simetria (ablação) | Nossa completa |
|---|---|---|---|
| Marmousi II | **0,919** | 0,930 | **0,941** |
| 4 poços, banda cheia | **0,323** | 0,343 | **0,352** |
| 4 poços, 5–15 Hz | **0,320** | 0,392 | **0,498** |

A comparação do paper é entre as colunas em negrito: +0,022 no Marmousi II, +0,029 nos poços em banda cheia (o intervalo cruza o zero) e +0,177 em 5–15 Hz.

**O que o artigo do Yang diz sobre simetria.** Ele usa inversão de polaridade e *horizontal flipping* só como aumento de dados no treino (p. R119). O artigo não descreve nenhuma média na inferência.

## 10. Onde a nossa versão do PASDNet difere do artigo

| Item | Artigo | Nossa implementação |
|---|---|---|
| **Adaptação ao campo (DA)** | **o método final é o PASDNet-DA**: o decoder é reajustado com a divergência de Jeffrey | testada em separado, seção 11 |
| Wavelet estatística | mapeamento de contração (Gao et al., 2017), 35 Hz dominante | espectro médio, Eq. (3), 43 Hz de frequência média |
| Banco | 16 wavelets, 20 a 50 Hz de frequência dominante | as 16, pela frequência média, e a original |
| Refletividade | 1.024 traços × 551 amostras | 1.024 × 512, a 4 ms |
| Separação do teste | traços sorteados | bloco contíguo, para não testar com vizinhos do treino |
| *Horizontal flipping* | não detalhado; o texto diz que muda a ordem das amostras | inversão do tempo |
| Canais, λ₁ e λ₂ | não informados | 16 a 256; 10 e 10⁻⁴ |

## 11. PASDNet-DA: o método final do Yang para o campo

No dado de campo, o próprio artigo relata que o PASDNet sem adaptação vai mal (p. R120) e propõe o PASDNet-DA. Por isso, nós também o testamos nos 4 poços.

**Passo 1.** Partir do PASDNet treinado na seção 2 e congelar o encoder.

**Passo 2.** Passar pela rede 1.500 traços sintéticos, com rótulo, e 3.500 traços do Marlim, sem rótulo. Em cada nível do decoder, menos a saída, as ativações médias do lote viram distribuições de soma 1: $P$ (sintético) e $Q$ (campo).

**Passo 3.** Medir a diferença entre elas com a divergência de Jeffrey (Eq. 6 do artigo):

$$D(P, Q) = \frac{1}{N}\left(\sum_i p_i \ln\frac{p_i}{q_i} + \sum_i q_i \ln\frac{q_i}{p_i}\right) \qquad (20)$$

**Passo 4.** Reajustar só o decoder, por 75 épocas (Eq. 7 do artigo):

$$\mathcal{L}_{DA} = \|\hat{r}_{sin} - r_{sin}\|_2^2 + \lambda_3\,D(P, Q), \qquad \lambda_3 = 10 \qquad (21)$$

O $\lambda_3$ e a taxa de aprendizado (10⁻⁴) são escolhas nossas, porque o artigo não os informa. O $\lambda_3$ foi escolhido no sintético, e não nos poços.

**Resultado nos 4 poços** (média de 3 sementes):

| r médio | PASDNet | PASDNet-DA | Nossa | Nossa − DA (90%) |
|---|---|---|---|---|
| Banda cheia | 0,323 | 0,264 | **0,352** | +0,088 (+0,029 a +0,127) |
| Filtrado, 45 Hz | 0,448 | 0,402 | **0,495** | +0,093 (+0,043 a +0,135) |
| 5–15 Hz | 0,320 | 0,208 | **0,498** | +0,290 (+0,213 a +0,370) |

A adaptação reduziu a divergência cerca de 20 vezes, mas piorou o r nos 4 poços e nas 3 medidas. Ativações parecidas não garantem uma refletividade correta. A nossa referência principal continua sendo o PASDNet, a versão mais forte do Yang neste campo. Isso vale para a nossa implementação e para o Marlim, e não invalida o resultado do artigo nos dados dele.
