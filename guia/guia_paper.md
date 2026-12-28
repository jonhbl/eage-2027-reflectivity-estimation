<div class="cover" markdown="1">

# Paper curto para o EAGE

**PASDNet com wavelets locais da MLP colorida, treino misto e inferência simétrica**

Guia de escrita: avaliação da submissão, plano do paper, cronograma de 10 dias, leituras e toda a teoria usada

26 de dezembro de 2026

</div>

**Como usar este guia**

- Para entender a proposta sem jargão, comece pela Parte II, seção 1. Os recortes e as dimensões estão na Parte V, seção 12.
- O que aproveitar das referências do paper anterior está na Parte II, seção 5, logo depois do plano da Introduction.
- A Parte I responde se vale submeter ao EAGE e prepara você para as perguntas dos revisores.
- A Parte II diz o que escrever em cada seção, com o orçamento de páginas e os números prontos.
- A Parte III é o cronograma de 10 dias, de 27/12 a 05/01.
- A Parte IV lista as leituras por prioridade e diz para qual seção cada uma serve.
- A Parte V explica a teoria por trás de cada peça da proposta, com as equações.
- As Partes VI e VII trazem as referências e os arquivos do projeto.

Todos os números vêm de `resultados/resultados.md`. As Tabs. 1 e 2 são reproduzidas pelo código desta pasta (parte A); os demais números vêm do repositório original (parte B).

# Parte I — Vale submeter ao EAGE?

**Sim.** É uma submissão adequada para um resumo expandido de 4 páginas, desde que as afirmações fiquem do tamanho da evidência.

## Pontos fortes

- **Problema claro.** As redes de deconvolução treinadas com sintéticos (Chai et al., 2021; Yang et al., 2025) usam uma única forma de wavelet, estimada do campo. O PASDNet dilata essa forma para cobrir de 20 a 50 Hz, mas a forma não muda. No Marlim, a frequência média da wavelet cai de cerca de 43 Hz no topo para 26 Hz na base, e a refletividade dos poços é azul.
- **Solução simples e barata.** O treino tem o mesmo número de traços e de épocas do PASDNet original. A inferência simétrica não exige novo treino.
- **Validação em dois níveis.** No Marmousi fora do treino, a proposta vence nos 12 cenários. No campo, são 4 poços cegos.
- **Comparação justa.** O PASDNet do Yang foi treinado como no artigo dele, com a mesma wavelet estatística do campo. Uma ablação separa a parte do ganho que vem da simetria.
- **Resultado de campo mais forte:** a recuperação da baixa frequência. Em 5–15 Hz, o r sobe de 0,32 para 0,50 e melhora nos 4 poços.

## Pontos fracos

Um revisor provavelmente vai notar:

- **Ganho modesto em banda cheia.** O r médio sobe de 0,323 para 0,352. O intervalo de 90% cruza o zero, e o ganho depende do poço 6-817, que não tem perfil sônico.
- **Pouca amostra de campo:** só 4 poços, de um único campo.
- **Novidade incremental.** A proposta muda os dados de treino e a inferência, não a rede.
- **Escolhas feitas depois de olhar o campo.** A receita mista foi definida depois de ver o resultado nos mesmos poços. O PASDNet foi reimplementado por nós, porque não usamos o código dos autores.

## Como posicionar

Venda o trabalho como **dados de treino adaptados ao campo e inferência simétrica para deconvolução com rede física**, e não como uma nova arquitetura. Ponha na frente:

1. a robustez no sintético quando a wavelet não é a do treino;
2. a recuperação da baixa frequência nos poços cegos;
3. o custo zero de treino.

Mostre a tabela por poço inteira, com o poço em que perdemos.

**Expectativa realista.** É o tipo de contribuição que o EAGE costuma aceitar: um método prático, comparado com um trabalho recente e validado com dado de campo. Para virar artigo de revista, faltariam mais poços ou mais campos e mais métodos de comparação.

## Perguntas prováveis dos revisores

| Pergunta | Resposta | Onde |
|---|---|---|
| Quanto do ganho vem da simetria? | No Marmousi: Yang 0,919, Yang + simetria 0,930, nossa 0,941, ou seja, cerca de metade. No campo, a simetria sozinha dá +0,020 ao Yang. | resultados.md, A |
| O ganho de campo é significativo? | No r de banda cheia, não: +0,029, com intervalo de −0,017 a +0,053. Em 5–15 Hz, sim: +0,18, de 0,10 a 0,22, e +0,16 sem o 6-817. | resultados.md, A |
| Por que não usar só as wavelets locais? | A mlp_branca (só as wavelets) vence nos 24 cenários sintéticos, mas no campo fica abaixo da mistura (0,346). A mistura mantém o comportamento da receita original. | resultados.md, B |
| A cor do treino não foi tirada dos próprios poços? | Sim. A faixa β de 0,25 a 1 foi escolhida depois de medir os poços (+0,19 a +0,85). Declare isso. A versão com β de 0 a 1 dá quase o mesmo resultado. | resultados.md, ressalvas |
| E a fase da wavelet? | O campo está perto da fase zero (curtose máxima em cerca de +5°), então a simetria temporal é aproximada. | repositório original, resultados.md 2 e 4 |
| O banco do Yang já não cobre essa variação? | Cobre a frequência (24 a 48 Hz), mas com uma só forma, distribuída de modo uniforme e sem ligação com o campo. O nosso traz as formas e as frequências locais, incluindo as graves da base, estimadas sem o viés da refletividade branca. Nenhum dos dois varia a wavelet dentro do traço. | Fig. 17; resultados.md, B |
| Qual é o custo? | O treino é igual ao do PASDNet. A inferência faz 4 passagens de uma rede 1D com 0,68 milhão de parâmetros. | — |
| Por que não comparar com o PASDNet-DA ou com Chen et al. (2023)? | A adaptação de domínio do PASDNet foi testada e piorou a correlação nos poços. O método de Chen et al. não foi reimplementado; cite-o como abordagem complementar, que estima a wavelet na inferência. | resultados.md, B |

# Parte II — Plano do paper

## 1. Mensagem central

> Treinar uma rede de deconvolução com uma única forma de wavelet, a estatística e as dilatações dela, ignora que a wavelet de campo muda no espaço e no tempo e que a refletividade real é azul. Misturar no treino as wavelets locais estimadas por uma MLP treinada com refletividade azul, e fazer a média da rede sobre as simetrias da deconvolução, melhora o sintético em todos os cenários testados. Também recupera, nos poços cegos, a baixa frequência que a rede original perde, sem custo extra de treino.

Cada seção deve sustentar uma parte dessa frase.

### A proposta em linguagem simples

**A ideia em uma frase.** Os exemplos de treino do Yang pouco se parecem com o Marlim. Nós deixamos esses exemplos mais parecidos com o campo e, na hora de aplicar, rodamos a rede 4 vezes e tiramos a média.

![Como um traço de treino é montado: em cima, a receita do Yang; embaixo, a nossa receita B](../figuras/didatico_receitas.png)

**Como o Yang treina** (linha de cima da figura):

- Uma única wavelet para o dado inteiro, a estatística, calculada direto da sísmica: média do espectro dos traços, supondo pulso simétrico (fase zero). No Marlim, ela tem cerca de 43 Hz.
- O banco são 16 versões dessa wavelet, esticadas ou comprimidas no tempo para frequências de 20 a 50 Hz, mais a original: 17 wavelets com a mesma forma. É como tocar o mesmo áudio mais devagar ou mais rápido.
- Cada traço de treino é a refletividade do Marmousi borrada por uma wavelet sorteada do banco, mais ruído. A rede aprende a desfazer o borrão.
- Na aplicação, a rede recebe só a sísmica de campo. Ela não recebe wavelet nenhuma.
- O que esse banco não cobre: cada traço de treino tem a mesma wavelet do topo à base, e a forma é sempre a mesma. No Marlim, o pulso fica mais grave com a profundidade, de cerca de 43 para 26 Hz.

**Peça 1: wavelets locais melhores (MLP colorida).**

- A MLP da Lorena é uma rede pequena que olha um trecho da sísmica e estima a wavelet daquele trecho. Com ela, dá para ter uma wavelet por região e por profundidade, em vez de uma só.
- Ela foi treinada com uma geologia em que detalhes grossos e finos têm o mesmo peso (refletividade branca). A geologia real tem mais detalhe fino (refletividade azul, painel e). A MLP confundia esse detalhe fino com um pulso agudo e estimava a frequência alta demais: +5,1 Hz de erro.
- Retreinada com refletividade azul, o erro cai para +1,9 Hz. Nos poços, o sintético feito com a wavelet dela se parece mais com a sísmica: 0,516, contra 0,485 da MLP original e 0,424 da estatística do Yang.
- Aplicada em 32 regiões do Marlim, no topo e na base, ela dá 64 wavelets locais (painel d), de cerca de 20 a 50 Hz: mais agudas no topo e mais graves na base. Os recortes exatos estão na Parte V, seção 12.

**Peça 2: treino misto.**

- Metade dos 30.000 traços de treino segue a receita do Yang (linha de cima). A outra metade usa as nossas wavelets e a refletividade azul (linha de baixo).
- O número de traços e de épocas é o mesmo, então o custo de treino é igual.
- Por que não trocar tudo? Só com a receita B, a rede ganha ainda mais no sintético com a refletividade dos poços, que é azul (+0,082), mas perde no Overthrust, que é branco (−0,032). Ou seja, ela só acerta se a geologia for de fato azul. A mistura mantém a maior parte do ganho no caso azul, não perde no branco e, no campo, dá o maior r entre as redes únicas (0,352, contra 0,346 só com a receita B).

**Peça 3: inferência simétrica.**

- A deconvolução tem duas simetrias:
    - se você troca o sinal da sísmica, a resposta certa também troca de sinal;
    - se você lê o traço de trás para frente, a resposta certa também sai invertida. Isso vale porque a wavelet é simétrica.
- A rede roda 4 vezes: no traço normal, com o sinal trocado, de trás para frente e com as duas coisas juntas. Cada resultado volta para a forma original e os quatro são promediados.
- É como fazer a mesma pergunta de quatro jeitos e ficar com a média: os erros que a rede comete de forma inconsistente se cancelam. Não precisa treinar de novo; custa só 4 passagens pela rede.

### O claim principal

> Adaptar ao campo os dados de treino do PASDNet, misturando à receita original wavelets locais estimadas com menos viés e refletividade azul, e usar inferência simétrica melhora a deconvolução em relação ao PASDNet treinado com a wavelet estatística única, sem custo extra de treino.

**O que sustenta o claim.** A métrica é o r, a correlação entre a refletividade predita e a verdadeira (1 seria perfeito).

- **Marmousi, na parte que nenhuma rede viu no treino:**
    - o r sobe de 0,919 para 0,941;
    - a nossa vence nos 12 cenários (4 wavelets × 3 níveis de ruído), inclusive quando o teste usa a própria wavelet do Yang;
    - cerca de metade do ganho vem da simetria.
- **Marlim, 4 poços cegos.** O resultado mais forte está na baixa frequência, de 5 a 15 Hz, que corresponde às camadas mais espessas:
    - a correlação com o poço sobe de 0,32 para 0,50, com ganho nos 4 poços;
    - nessa faixa, o Yang fica abaixo da própria sísmica de entrada (0,45). Ou seja, a rede dele perde informação que já estava no dado. A nossa recupera boa parte dela, mas não toda: fica acima da sísmica na média dos 4 poços (0,50), abaixo dela no 9-MLL-33D (0,34 contra 0,55) e, sem o 6-817, abaixo na média (0,51 contra 0,54).
- **Correlação total no campo (todas as frequências):** a média sobe de 0,323 para 0,352. Mas o ganho varia por poço (perdemos no 1-BRSA-15) e o intervalo de confiança cruza o zero. É uma melhora média, não garantida.

O que não afirmar está na seção 8.

## 2. Formato

O EAGE Annual aceita resumos expandidos de até 4 páginas A4 no template oficial, em inglês. As seções do template são Introduction, Method and/or Theory, Examples, Conclusions, Acknowledgements e References. Confira o template e as regras da chamada atual: o limite de páginas, se inclui referências e figuras, e o resumo curto do sistema de submissão.

## 3. Opções de título

- *Field-adapted training wavelets and symmetric inference for physics-assisted seismic deconvolution*
- *Beyond a single static wavelet: local MLP wavelets and symmetric inference for PASDNet*
- *Training physics-assisted deconvolution networks with locally estimated wavelets: Marlim field example*

## 4. Orçamento de páginas

| Seção | Páginas | Conteúdo | Figuras e tabelas |
|---|---|---|---|
| Título, autores e Introduction | 0,7 | problema, lacuna, proposta e contribuições | — |
| Method | 1,1 | PASDNet; MLP colorida; receita mista; inferência simétrica; 3 ou 4 equações | Fig. 1, fluxograma |
| Examples: Marmousi | 0,8 | protocolo, resultados e ablação da simetria | Fig. 2, seção; Tab. 1 |
| Examples: Marlim | 0,8 | poços cegos, métricas, tabela por poço e limites | Tab. 2 |
| Conclusions | 0,25 | 3 ou 4 frases | — |
| Acknowledgements e References | 0,35 | 8 a 12 referências | — |

**Sobre a figura da arquitetura.** A novidade está nos dados de treino e na inferência, não na U-Net. Por isso, recomendo usar o fluxograma como Fig. 1 e citar a arquitetura do Yang em uma frase. Guarde a figura da arquitetura completa para a apresentação ou o pôster, ou para o caso de sobrar espaço.

![Fig. 1 sugerida: fluxograma](../figuras/14_fluxograma.png)

## 5. O que escrever em cada seção

### Introduction (4 parágrafos)

1. **Contexto.**
    - A deconvolução esparsa clássica precisa da wavelet conhecida (Velis, 2008; Chai et al., 2014).
    - Redes de deconvolução dispensam esse passo, mas são treinadas com sintéticos, porque não há refletividade de referência no campo (Chai et al., 2021; Yang et al., 2025).
2. **Lacuna.**
    - Essas redes treinam com uma única forma de wavelet. Chai et al. (2021) supõem uma wavelet conhecida e invariante no tempo. O PASDNet dilata a wavelet estatística de 20 a 50 Hz, mas cada traço de treino tem uma só wavelet, do topo à base, e a refletividade é a branca do Marmousi.
    - Só que a wavelet muda no tempo por atenuação: no Marlim, a frequência média cai de cerca de 43 para 26 Hz. Cite Kjartansson (1979) ou Margrave et al. (2011).
    - Quem trata a wavelet não estacionária paga um preço. Chai et al. (2014) exigem o Q estimado antes. Chen et al. (2023) estimam a wavelet variável junto com a refletividade, com duas redes dentro de uma otimização alternada.
    - Além disso, a refletividade dos poços é azul (β de 0,19 a 0,85), o que puxa a estimativa estatística da wavelet para frequências altas. Cite Walden e Hosken (1985).
3. **Proposta, em três contribuições:**
    - a MLP de estimativa de wavelet de Santos et al. (2024), retreinada com refletividade azul, que dá wavelets locais com menos viés;
    - o treino misto, metade na receita do Yang e metade com as wavelets locais e a refletividade azul, com o mesmo custo;
    - a inferência simétrica, que faz a média sobre a polaridade e a inversão do tempo, sem novo treino.
    - Uma frase de continuidade com o paper anterior: lá, a wavelet da MLP condiciona a U-Net+FiLM na inferência; aqui, a MLP só monta os dados de treino, e a inferência não precisa de wavelet nenhuma.
4. **Validação.** Diga que a proposta foi testada no bloco do Marmousi que nenhuma rede viu e em 4 poços cegos do Marlim, sempre contra o PASDNet treinado como no artigo original.

### O que aproveitar da introdução do paper anterior

A introdução anterior tem 7 parágrafos e cerca de 25 referências, o tamanho certo para revista. Aqui ela precisa caber em 0,7 página, com 8 a 12 referências no paper inteiro. Use as chaves do .bib antigo.

| Chave no .bib | Decisão | Para quê |
|---|---|---|
| `yang2025seismic` | manter | A referência de comparação, no parágrafo 1 e no Method 2.1. O texto antigo descreve o PASDNet-DA; aqui a comparação é com o PASDNet sem a adaptação de domínio. Diga em meia frase que a adaptação não melhorou no Marlim. |
| `santos2024automatic` | manter | A origem da MLP de wavelet, no Method 2.2. É o "trabalho de origem da MLP" que faltava na lista de referências. |
| `chai2021deep` | manter | A frase antiga "trained under the assumption of a known, time-invariant seismic wavelet" é exatamente a lacuna deste paper. |
| `chen2023nonstationary` | manter | O trabalho mais próximo: deep learning com wavelet variável no tempo. A diferença é que eles estimam a wavelet junto com a refletividade, e nós usamos as wavelets locais só para gerar o treino. Jinghuai Gao é coautor deste e do PASDNet, então um revisor desse grupo vai conhecer os dois. |
| `chai2014sparse` | manter | O título é *Sparse reflectivity inversion for nonstationary seismic data*: deconvolução esparsa com dado não estacionário, mas com Q estimado antes. Confira se é essa a entrada do .bib. |
| `velis2008stochastic` | manter, uma frase | Deconvolução esparsa clássica, que precisa da wavelet. Também usa o Marmousi2. |
| o paper anterior (U-Net+FiLM) | manter, se já foi submetido ou publicado | A frase de continuidade do parágrafo 3. Confira como o EAGE aceita citar trabalho em revisão. |
| `xu2025frequency` | opcional | Só se sobrar espaço para "redes como modelos inversos diretos, de banda larga". |
| `anjom2024machine` | opcional | Uma revisão de deep learning em sísmica, no lugar da lista de aplicações. |
| `taylor1979deconvolution`, `levy1982deconvolution`, `sacchi1997reweighting`, `porsani1998mixed`, `zhang2011seismic`, `wang2014stochastic` | cortar | Histórico da deconvolução esparsa. Não cabe em 4 páginas e não sustenta o argumento. |
| `martin2021framework`, `zhang2018a_noise`, `wu2019white`, `birnie2022transfer`, `zhang2022regularized`, `alfarraj2019semisupervised`, `fernandes2024cycle`, `alaudah2019machine`, `santos2025seismic` | cortar | Lista de aplicações de deep learning em sísmica. Nenhuma sustenta o argumento deste paper. |
| `pereg2020sparse` | cortar | Multitraço com RNN; o nosso é traço a traço. |

**Frases do texto antigo que dá para reaproveitar.** Reescreva em vez de copiar, porque o sistema de submissão pode checar similaridade com o seu paper anterior.

- **Chai et al. (2021):** a frase da wavelet conhecida e invariante no tempo vira o centro da lacuna.
- **Yang et al. (2025):** encurte para meia frase ("a U-Net with a physics-assisted convolutional forward module").
- **Chen et al. (2023):** reaproveite a descrição e acrescente a diferença para a nossa proposta.
- **A MLP:** "trained on a synthetic 1D dataset comprising a broad frequency range and different types of wavelets" vai para o Method 2.2, com o acréscimo de que o treino original usava refletividade branca.
- **Não repita** o fecho antigo, "without imposing explicit physics-based constraints in the loss function". O PASDNet tem o termo físico na função de custo.

**Lista final sugerida (12 referências):** Yang et al. (2025); Santos et al. (2024); Chai et al. (2021); Chen et al. (2023); Chai et al. (2014); Velis (2008); Walden e Hosken (1985); Margrave et al. (2011); Martin et al. (2006); Puny et al. (2022) ou Cohen e Welling (2016); Shanmugam et al. (2021); e o paper anterior. Se faltar espaço, corte Velis (2008) e Margrave et al. (2011).

### Method

- **2.1 PASDNet (referência).**
    - Descreva a U-Net 1D aplicada traço a traço e a função de custo física, Eq. (10) da Parte V.
    - O treino usa a wavelet estatística e as dilatações dela de 20 a 50 Hz, com o Marmousi II.
    - Uma frase: os números de canais (16 a 256) são nossos, porque o artigo não os informa.
- **2.2 MLP colorida.**
    - Descreva a MLP original (Santos et al., 2024), que recebe uma janela de 512 amostras e devolve a wavelet.
    - Ela é retreinada com refletividade filtrada por f<sup>β</sup>, Eq. (9).
    - Uma frase de resultado: com β = 1, o viés de frequência cai de +5,1 para +1,9 Hz.
    - Banco local: 32 regiões × 2 metades do tempo (64 wavelets), mais a wavelet média da MLP e as dilatações dela.
- **2.3 Receita mista.** Apresente a Eq. (11) e diga que o número de traços e de épocas é o mesmo. Se couber, dê a intuição em uma frase: com um prior misto, a média a posteriori escolhe sozinha a receita que explica o traço (Eq. 12).
- **2.4 Inferência simétrica.** Apresente a Eq. (14) e justifique em uma frase: a deconvolução é ímpar na polaridade e, com wavelet de fase zero, comuta com a inversão do tempo. O custo são 4 passagens.
- **Legenda da Fig. 1:** em azul, o que é do Yang; em amarelo, o que este trabalho acrescenta.

### Examples: Marmousi

- **Protocolo:**
    - os últimos 10% dos traços (103), que nenhuma das redes usou no treino;
    - 4 wavelets: a estatística do Yang (43 Hz), a da MLP (34 Hz) e as variáveis de 48 a 32 Hz e de 43 a 26 Hz;
    - ruído de 5, 10 e 20 dB, com 10 realizações;
    - 3 treinos de cada rede;
    - métrica: o r por traço.
- **Tab. 1:** uma linha por wavelet e três colunas: Yang, Yang + simetria e nossa.
- **Texto:**
    - a nossa vence nos 12 cenários, por +0,022 (de 0,021 a 0,023), inclusive com a própria wavelet do Yang;
    - cerca de metade do ganho vem da simetria.
- **Fig. 2** (seção): aponte o zoom de 1.840 a 2.350 ms, onde a wavelet tem a frequência mais baixa. Ali o r é 0,864 para o Yang e 0,916 para a nossa.

![Fig. 2 sugerida: seção do Marmousi](../figuras/13_marmousi_section_en.png)

### Examples: Marlim

- **Dados:** sísmica 3D com amostragem de 4 ms e 4 poços cegos. Explique como a refletividade do 6-BRSA-817 foi obtida sem o perfil sônico.
- **Métricas:**
    - o r com a refletividade do poço, depois do ajuste de tempo da amarração, que é o mesmo para todos os métodos;
    - o r filtrado, em que os dois sinais passam por uma Ricker de 45 Hz antes da correlação.
- **Tab. 2:** r e r filtrado por poço. A coluna de 5–15 Hz é opcional.
- **Texto:**
    - o r médio sobe de 0,323 para 0,352, e o filtrado de 0,448 para 0,495;
    - a nossa ganha no 6-817 e no 9-33D, empata no 4-MLL-4 e perde no 1-15;
    - a perda no 1-15 vem do conteúdo acima de 50 Hz, onde a sísmica não tem sinal;
    - em 5–15 Hz, o r sobe de 0,32 para 0,50, com ganho nos 4 poços. Nessa banda, o Yang fica abaixo da própria sísmica (0,45). Compare as redes entre si, e não com a sísmica: sem o 6-817, a sísmica (0,54) fica acima das duas.
- **Frase de limites:** são só 4 poços; o 6-817 não tem sônico; o intervalo do r de banda cheia cruza o zero; e as variantes foram comparadas nos mesmos poços.

### Conclusions

Escreva 3 ou 4 frases:

1. Treinar com uma única forma de wavelet limita a rede.
2. As wavelets locais, a receita mista e a simetria dão ganhos consistentes no sintético e recuperam a baixa frequência no campo, sem custo extra de treino.
3. Próximos passos: mais poços e campos, adaptar a wavelet na inferência e usar traços vizinhos (2D ou 3D).

## 6. Figuras e tabelas disponíveis

| Uso | Arquivo | Situação |
|---|---|---|
| Fig. 1, fluxograma | `figuras/14_fluxograma.png` | em inglês |
| Arquitetura (opcional) | `.../15_arquitetura.png` | em inglês |
| Fig. 2, seção do Marmousi | `.../13_marmousi_section_en.png` | em inglês (a versão em português é `13_marmousi_secao.png`) |
| Barras: Marmousi e poços | `.../12_yang_vs_ours_en.png` | em inglês; repete as tabelas |
| Wavelets: forma, espectro e frequência no tempo (opcional) | `.../16_wavelets_en.png` | em inglês; o painel (c) sozinho motiva o problema na Introduction |
| Bancos de treino do Yang e nosso (opcional) | `.../17_bancos_en.png` | em inglês; responde "o banco do Yang já não cobre isso?" |
| Tabelas 1 e 2 | números na seção 7 abaixo | montar no template |

## 7. Números prontos

**Tab. 1: Marmousi II, bloco fora do treino** (r médio; 5, 10 e 20 dB; 10 realizações; 3 treinos)

| Wavelet | Yang | Yang + simetria | Nossa |
|---|---|---|---|
| estatística, 43 Hz (a do Yang) | 0,924 | 0,935 | 0,945 |
| MLP, 34 Hz | 0,912 | 0,924 | 0,934 |
| variável, de 48 a 32 Hz | 0,922 | 0,933 | 0,943 |
| variável, de 43 a 26 Hz | 0,919 | 0,930 | 0,940 |
| todas | 0,919 | 0,930 | 0,941 (+0,022; de 0,021 a 0,023; 12/12) |

**Tab. 2: Marlim, poços cegos** (média de 3 treinos)

| Poço | r, Yang | r, nossa | r filtrado, Yang | r filtrado, nossa | 5–15 Hz, Yang | 5–15 Hz, nossa |
|---|---|---|---|---|---|---|
| 1-BRSA-15 | 0,362 | 0,326 | 0,470 | 0,458 | 0,728 | 0,772 |
| 6-BRSA-817 | 0,516 | 0,633 | 0,455 | 0,622 | 0,254 | 0,475 |
| 4-MLL-4 | 0,251 | 0,247 | 0,535 | 0,564 | 0,364 | 0,407 |
| 9-MLL-33D | 0,162 | 0,201 | 0,333 | 0,337 | −0,065 | 0,337 |
| média | 0,323 | 0,352 | 0,448 | 0,495 | 0,320 | 0,498 |

**Outros números úteis**

- **Diferença da nossa para o Yang no campo:** r +0,029 (de −0,017 a +0,053); r filtrado +0,047 (de −0,003 a +0,067); 5–15 Hz +0,18 (de 0,10 a 0,22), e sem o 6-817 +0,16 (de 0,09 a 0,23).
- **Desvio entre treinos no r de campo:** 0,003 na nossa e 0,018 no Yang.
- **MLP colorida, sintético com β = 1:** o erro de frequência cai de +5,1 Hz (MLP original) para +1,9 Hz, e a correlação de forma sobe de 0,953 para 0,988.
- **MLP colorida, campo:** a wavelet média dela amarra os poços com 0,516, contra 0,485 da MLP original e 0,424 da estatística.
- **Wavelet do Marlim:** cerca de 43 Hz no topo e 26 Hz na base pela MLP colorida (47 e 28 Hz pela MLP original, que superestima a frequência). A refletividade dos poços tem inclinação espectral β de +0,19 a +0,85.
- **Rede:** 680.833 parâmetros; λ1 = 10 e λ2 = 10⁻⁴; 70 épocas; 30.000 traços de treino.

## 8. O que não afirmar

- **Ganho significativo de banda cheia no campo:** não afirme. Diga que a média melhora e mostre a tabela por poço.
- **Ganho de resolução:** não afirme. O teste em cunha não separa os métodos com amostragem de 4 ms.
- **Testes de hipótese:** não use valores-p. Reporte os intervalos de 90% do bootstrap.
- **Ganho que vem só das wavelets:** não atribua tudo a elas. Cerca de metade, no Marmousi, vem da simetria.
- **Que a rede supera a sísmica em 5–15 Hz:** não afirme. Ela supera na média dos 4 poços, mas fica abaixo no 9-MLL-33D e, sem o 6-817, abaixo na média. Afirme que ela recupera boa parte da baixa frequência que o PASDNet original perde.
- **Que a rede aprende a não estacionariedade no treino:** não afirme. Nos dois bancos, cada traço de treino tem uma wavelet estacionária. Afirme que as wavelets de treino representam a variação da wavelet de campo no espaço e no tempo. A wavelet que varia dentro do traço aparece só nos cenários de teste.

## 9. Glossário PT → EN

| Português | English |
|---|---|
| receita mista | mixed training recipe |
| inferência simétrica | symmetric (group-averaged) inference |
| média de aumentos no teste | test-time augmentation (TTA) |
| MLP colorida | MLP retrained with blue (coloured) reflectivity |
| refletividade azul / branca | blue / white reflectivity |
| wavelet estatística | statistical wavelet |
| dilatação da wavelet | wavelet dilation (frequency warping) |
| poço cego | blind well |
| amarração de poço | well tie |
| r filtrado | band-limited correlation (45 Hz Ricker) |
| inversão do tempo | time reversal |

# Parte III — Cronograma de 10 dias

As tarefas foram pensadas para cerca de 4 a 5 horas por dia, com folga nos feriados. Escrever o método e os resultados antes da introdução evita reescrever.

| Dia | Data | Tarefa | Entrega no fim do dia | Leitura do dia |
|---|---|---|---|---|
| 1 | dom 27/12 | Ler este guia. Fixar o título e a mensagem central. Baixar o template do EAGE e conferir o prazo e as regras. | template com títulos das seções e figuras posicionadas | Mensh e Kording (2017), inteiro (30 min); 2 ou 3 resumos expandidos recentes do EAGE sobre deconvolução com deep learning, no EarthDoc, só para ver a estrutura e quanto cabe em cada seção; Yang et al. (2025): resumo, método e exemplos |
| 2 | seg 28/12 | Method 2.1 e 2.2 (PASDNet e MLP colorida) | rascunho de 2.1 e 2.2 com as Eqs. 10 e 9 | Santos et al. (2024): arquitetura e dados de treino; o método do paper anterior, na parte da MLP; Walden e Hosken (1985), seções de resultados |
| 3 | ter 29/12 | Method 2.3 e 2.4 (receita mista e simetria); legenda da Fig. 1 | Method completo | Puny et al. (2022), introdução, ou Cohen e Welling (2016), seções 1 a 3; Shanmugam et al. (2021), introdução |
| 4 | qua 30/12 | Examples, Marmousi: Tab. 1, Fig. 2 e texto | Marmousi completo | Martin et al. (2006), só a descrição do modelo; a seção de exemplos sintéticos do Yang, para ver como ele relata os números |
| 5 | qui 31/12 | Examples, Marlim: Tab. 2, texto e frase de limites (dia leve) | Marlim completo | a descrição do Marlim e dos poços no paper anterior, para reaproveitar |
| 6 | sex 01/01 | Folga. Se quiser, revisar as figuras impressas. | — | — |
| 7 | sáb 02/01 | Introduction (4 parágrafos) e lista de referências | rascunho completo | a introdução do paper anterior e a tabela "O que aproveitar" da Parte II, seção 5; Chen et al. (2023), resumo e introdução; Chai et al. (2014), resumo; Margrave et al. (2011), introdução |
| 8 | dom 03/01 | Conclusions e resumo curto; cortar até caber em 4 páginas | versão de 4 páginas | Gopen e Swan (1990), antes de cortar: use as regras deles para revisar frase por frase |
| 9 | seg 04/01 | Enviar aos coautores. Conferir cada número contra o resultados.md e cada referência (volume e páginas) contra o .bib. | versão revisada | — |
| 10 | ter 05/01 | Revisão final, formatação e submissão | resumo submetido | Instruções aos autores do EAGE, de novo, como checklist |

**Folga.** Se o prazo do EAGE for depois de 05/01, use a folga para a revisão dos coautores, e não para acrescentar experimentos.

# Parte IV — Leituras

As prioridades são: E = essencial, U = útil, O = opcional.

| Prior. | Referência | O que ler | Para |
|---|---|---|---|
| E | Yang et al. (2025), PASDNet | tudo; atenção à função de custo, ao Apêndice A (dilatação) e aos exemplos | Intro, Method 2.1 |
| E | Santos et al. (2024), a MLP de wavelet | arquitetura, dados de treino e resultados | Method 2.2 |
| E | O seu paper anterior (U-Net+FiLM) | introdução, método da MLP e descrição do Marlim, para condensar e reaproveitar | Intro, Method 2.2, Examples |
| E | Chen et al. (2023) | resumo e introdução: a abordagem com wavelet variável que mais se parece com a nossa | Intro |
| E | Walden e Hosken (1985) | resultados sobre o espectro da refletividade (azul) | Intro, Method 2.2 |
| E | Margrave, Lamoureux e Henley (2011) | introdução e modelo não estacionário | Intro |
| U | Chai et al. (2021) | introdução e preparação dos dados | Intro |
| U | Chai et al. (2014) | resumo: deconvolução esparsa com dado não estacionário | Intro |
| O | Velis (2008) | resumo | Intro |
| U | Kjartansson (1979) | o modelo de Q constante (só a ideia) | Intro |
| U | Saggaf e Robinson (2000) | por que a refletividade não branca atrapalha a deconvolução clássica | Intro |
| O | Wu, Fu e Meng (2007) | introdução: deconvolução cega com refletividade não branca | Intro |
| U | Cohen e Welling (2016) | seções 1 a 3: equivariância e grupos | Method 2.4 |
| U | Shanmugam et al. (2021) | introdução: média de aumentos no teste | Method 2.4 |
| U | Puny et al. (2022) | introdução e seção 2: média sobre o grupo (frame averaging) | Method 2.4 |
| O | Wang et al. (2019); Han et al. (2025) | introduções: TTA formalizado e TTA em sísmica | Method 2.4 |
| U | Tobin et al. (2017) | ideia de randomização de domínio | Method 2.3 |
| U | Ronneberger, Fischer e Brox (2015) | a figura da U-Net | Method 2.1 |
| U | Martin, Wiley e Marfurt (2006) | descrição do Marmousi II | Examples |
| O | Elesedy e Zaidi (2021) | o resultado principal: a média sobre o grupo não piora o erro | teoria da 2.4 |
| O | Künsch (1989); Politis e Romano (1992) | ideia do bootstrap em blocos | intervalos |
| O | Robinson e Treitel (1980); Yilmaz (2001) | capítulos de deconvolução | base teórica |
| O | Instruções aos autores do EAGE (site da conferência) | formato e regras | formatação |

**Para escrever bem**

| Prior. | Leitura | O que tirar dela | Quando |
|---|---|---|---|
| E | Mensh e Kording (2017), *Ten simple rules for structuring papers* | uma mensagem central por paper; cada parágrafo com contexto, conteúdo e conclusão; a introdução vai do geral à lacuna | dia 1 |
| E | 2 ou 3 resumos expandidos recentes do EAGE Annual sobre deconvolução ou inversão com deep learning (EarthDoc) | quanto cabe em cada seção, como mostram uma tabela de resultados em 4 páginas, tamanho das legendas | dia 1 |
| U | Gopen e Swan (1990), *The science of scientific writing* | sujeito perto do verbo; a informação velha no começo da frase e a nova no fim | dia 8 |

Como ler rápido: primeiro o resumo e as figuras, depois só a seção indicada. Anote uma frase por referência dizendo o que ela sustenta no seu texto.

# Parte V — Teoria

## 1. Modelo convolucional e deconvolução

O traço sísmico é a convolução da wavelet com a refletividade, mais ruído:

$$s(t) = (w \ast r)(t) + n(t) \quad \Leftrightarrow \quad S(f) = W(f)\,R(f) + N(f)$$

Deconvolver é estimar r a partir de s. O problema é mal posto: a wavelet tem banda limitada, então as frequências em que |W(f)| é pequeno não podem ser recuperadas sem uma informação a priori. Os métodos clássicos impõem essa informação explicitamente, por exemplo com o filtro de Wiener ou com a deconvolução esparsa. As redes neurais a aprendem dos dados de treino. **Por isso a escolha dos dados de treino, com as wavelets e a refletividade, define o prior da rede.** Este é o ponto central do paper.

## 2. Refletividade e a sua cor

A refletividade de incidência normal vem da impedância Z = ρv:

$$r_k = \frac{Z_{k+1} - Z_k}{Z_{k+1} + Z_k} \approx \frac{1}{2}\,\Delta \ln Z_k$$

O código usa a segunda forma, metade da diferença de ln(ρv). O espectro de amplitude da refletividade costuma seguir uma lei de potência:

$$|R(f)| \propto f^{\beta}, \qquad \beta = 0\ \mathrm{(branca)}, \qquad \beta > 0\ \mathrm{(azul)}$$

Perfis de poço tendem a ter refletividade azul (Walden e Hosken, 1985). Nos 4 poços do Marlim, β vai de +0,19 a +0,85. O Marmousi II e a hipótese do método estatístico são próximos de branco.

**O que citar sobre a refletividade azul.**

- Que a refletividade real é azul: Walden e Hosken (1985), com perfis de várias bacias; Rosa e Ulrych (1991).
- Que isso atrapalha a deconvolução e a estimativa clássica da wavelet: Saggaf e Robinson (2000); Wu, Fu e Meng (2007), deconvolução cega com refletividade não branca.
- Que o espectro dos poços é usado para moldar a sísmica: a inversão colorida (Lancaster e Whitcombe, 2000) e o "spectral blueing".
- Em redes neurais, não encontramos trabalho que treine o estimador de wavelet ou a rede de deconvolução com refletividade azul. Em geral, o treino usa séries esparsas, refletividade branca ou a de modelos como o Marmousi. Isso é parte da contribuição. Antes de afirmar, faça mais uma busca no Google Scholar ("coloured reflectivity" deep learning, "non-white reflectivity" neural network, "spectral blueing" deep learning) e use "to our knowledge".

## 3. Wavelet estatística e o viés de frequência

Se a refletividade for branca, o espectro médio dos traços é proporcional ao da wavelet. A wavelet estatística de fase zero é então a transformada inversa do espectro médio suavizado:

$$\hat{W}(f) = \overline{|S(f)|} = |W(f)|\;\overline{|R(f)|} \propto |W(f)|\, f^{\beta}$$

Na implementação, cada traço recebe uma janela de Hann, a FFT tem 1.024 pontos, o espectro médio é suavizado em 5 amostras e a wavelet é cortada em 129 amostras com outra janela de Hann (`codigo/wavelets.py`, `statistical_wavelet`).

A última igualdade mostra o viés: com refletividade azul (β > 0), o fator f<sup>β</sup> inclina o espectro estimado para cima, e a wavelet sai com frequência média maior do que a real. A frequência média (centroide) é:

$$\bar{f} = \frac{\sum_f f\,|W(f)|}{\sum_f |W(f)|}$$

No nosso sintético com β = 1, o método estatístico superestima a frequência em +4,9 Hz, e a MLP original em +5,1 Hz (resultados.md, parte B).

## 4. Wavelet não estacionária

Por atenuação, as frequências altas se perdem com o tempo de propagação. No modelo de Q constante (Kjartansson, 1979), a amplitude de cada frequência decai como:

$$A(f, t) = \exp\left(-\frac{\pi f t}{Q}\right)$$

A wavelet efetiva fica mais grave com a profundidade. O traço passa a ser uma convolução não estacionária (Margrave, 1998; Margrave et al., 2011):

$$s(t) = \int w(t - \tau;\, \tau)\; r(\tau)\; d\tau$$

No Marlim, a MLP colorida estima cerca de 43 Hz no topo da janela e 26 Hz na base (a MLP original, 47 e 28 Hz). Uma wavelet única é uma média: mais aguda que a real na base e mais grave no topo. No sintético, a wavelet variável é feita com um banco de dilatações e um perfil de frequência linear no tempo (`codigo/wavelets.py`, `nonstationary`).

## 5. Dilatação da wavelet (Apêndice A do PASDNet)

Para gerar versões da wavelet com outras frequências mantendo a forma, o PASDNet distorce o eixo de frequência pela transformação bilinear:

$$\omega' = 2 \arctan\left(a\,\tan\frac{\omega}{2}\right), \qquad a = \frac{\tan(\pi f_0 \Delta t)}{\tan(\pi f \Delta t)}$$

Aqui ω = 2πfΔt é a frequência normalizada, f0 é a frequência média da wavelet original e f é a frequência desejada. Com a > 1, a wavelet fica mais grave. O banco do Yang tem a wavelet estatística e as 16 dilatações dela com frequências nominais de 20 a 50 Hz, de 2 em 2 Hz (`codigo/wavelets.py`). As frequências médias resultantes vão de 24 a 48 Hz e cobrem as do Marlim. O banco dá robustez a um erro de frequência, mas tem uma só forma, e cada traço de treino usa uma só wavelet, estacionária. O nosso banco também é estacionário por traço; a diferença é que as formas e as frequências vêm das wavelets locais do campo (Fig. 17).

## 6. MLP de estimativa de wavelet e a versão colorida

**A rede original (Lorena).** É uma MLP com 512 entradas, camadas de 300, 300 e 200 neurônios com tanh e dropout de 0,1, e 512 saídas. A entrada é uma janela do traço padronizada. A saída é a wavelet de 129 amostras centrada em 512 zeros. A perda é log-cosh. Ela foi treinada com sintéticos de refletividade branca (`code_paper/`).

**A versão colorida** (`codigo/mlp.py`) mantém a rede, a perda e a saída e muda os dados de treino:

- **Refletividade:** metade em séries esparsas do trabalho original e metade em traços do Marmousi II (parte de treino) e do Overthrust, com sinal e sentido do tempo sorteados.
- **Cor:** cada série é filtrada por max(f, 4 Hz)^β, preservando a energia, com β sorteado de 0,25 a 1:

$$r_{\beta} = \mathcal{F}^{-1}\left[\max(f, 4\,\mathrm{Hz})^{\beta}\; \mathcal{F}[r]\right] \cdot \frac{\|r\|}{\|r_{\beta}\|}, \qquad \beta \sim U(0.25,\ 1)$$

- **Wavelets:** dois terços são as famílias analíticas do trabalho original e um terço são dilatações da wavelet estatística do Marlim, de 15 a 60 Hz. Todas têm fase zero.
- **Ruído e janelas:** ruído de 0 a 25 dB, branco ou de banda limitada, e janelas de 200 a 512 amostras com janela de Hann.
- **Treino:** 126.000 exemplos, Adam com taxa de 10⁻³ e decaimento cosseno, 40 épocas.

**Por que a cor corrige o viés.** A rede aprende a wavelet mais provável dado o traço, sob o prior dos dados de treino. Se o treino tem refletividade azul, a rede aprende que a inclinação f<sup>β</sup> faz parte da refletividade e não a atribui à wavelet. Um controle retreinado com β = 0 não corrige o viés (+5,6 Hz com β = 1), então o ganho vem da cor, e não de treinar de novo.

**O custo** é um viés de −4,0 Hz quando a refletividade é de fato branca. No Marlim, que é azul, a versão colorida acerta melhor: com β = 1, o erro é de +1,9 Hz e a correlação de forma é 0,988.

**Banco local** (`codigo/bancos.py`):

- Parte dos 3.500 traços do Marlim a mais de 500 m dos poços, agrupados em 32 regiões por k-means.
- Em cada região, a MLP colorida estima a wavelet média de cada metade do tempo: 64 wavelets locais.
- Somam-se a wavelet média da MLP e as 16 dilatações dela, num total de 81 wavelets.

## 7. PASDNet (Yang et al., 2025)

**Arquitetura.** U-Net 1D (Ronneberger et al., 2015) aplicada traço a traço:

- uma convolução de entrada de tamanho 3;
- 5 níveis com blocos de duas sequências de convolução 1D (kernel 3), normalização em lote e ReLU;
- max pooling de passo 2 na descida e convolução transposta na subida;
- concatenação com o encoder (conexões de salto) e convolução 1 × 1 na saída.

Usamos 16, 32, 64, 128 e 256 canais, num total de 680.833 parâmetros. O artigo não informa os canais.

**Função de custo** (as normas são médias por amostra):

$$\mathcal{L} = \|w \ast \hat{r} - s\|_2^2 + \lambda_1\, \|\hat{r} - r\|_2^2 + \lambda_2\, \|\hat{r}\|_1, \qquad \lambda_1 = 10,\ \lambda_2 = 10^{-4}$$

- O primeiro termo é físico: a refletividade prevista, convolvida com a wavelet do traço, deve reproduzir o traço.
- O segundo é supervisionado.
- O terceiro favorece saídas esparsas.

**Treino:**

- 30.000 traços sintéticos do Marmousi II (90% dos traços), com wavelet sorteada do banco;
- ruído de banda limitada de 0 a 20 dB;
- aumento com −s e com a inversão do tempo, que triplica os exemplos (90.000 por época);
- divisão pelo máximo global e 70 épocas.

A versão com adaptação de domínio (PASDNet-DA) não melhorou no Marlim e não entra no paper.

![Arquitetura completa](../figuras/15_arquitetura.png)

## 8. Receita mista

O treino passa a sortear cada traço de uma mistura de duas distribuições:

$$p_{\mathrm{mix}}(s, r) = \frac{1}{2}\, p_A(s, r) + \frac{1}{2}\, p_B(s, r)$$

- **A (Yang):** refletividade branca do Marmousi convolvida com o banco estatístico.
- **B (nossa):** a mesma refletividade colorida por f<sup>β</sup> (β de 0,25 a 1, com 4 cópias por traço), convolvida com o banco local da MLP colorida.

São 15.000 traços de cada receita, com as mesmas épocas, o mesmo ruído e os mesmos aumentos. O custo de treino é igual ao do PASDNet.

**Por que misturar.** Com perda quadrática, a melhor rede possível é a média a posteriori E[r | s] sob a distribuição de treino. Sob um prior misto, ela é uma combinação das médias de cada receita, ponderada pela evidência de cada uma:

$$\mathbb{E}_{\mathrm{mix}}[r \mid s] = \frac{p_A(s)\,\mathbb{E}_A[r \mid s] + p_B(s)\,\mathbb{E}_B[r \mid s]}{p_A(s) + p_B(s)}$$

Ou seja, a rede pode "escolher", traço a traço, a receita que melhor explica os dados. Isso protege contra um prior errado: se o campo estiver entre as duas condições, nenhuma delas sozinha precisa estar certa. É a mesma ideia da randomização de domínio (Tobin et al., 2017), mas sem descartar o prior original.

**As ablações sustentam isso:**

- só a cor azul (estatistica_cor) ajuda pouco;
- só as wavelets locais (mlp_branca) melhoram todos os cenários sintéticos;
- só a receita B (mlp_cor) melhora os poços, mas perde no Overthrust;
- a mistura equilibra os dois casos, com resultado próximo ao conjunto de duas redes, mas com metade do custo de inferência.

## 9. Inferência simétrica

**Simetrias da deconvolução.** Seja D o operador ideal de deconvolução, P a troca de polaridade (s → −s) e R a inversão do tempo. Como D é linear, e como uma wavelet de fase zero é simétrica (Rw = w, logo R(w ∗ r) = w ∗ Rr):

$$D(-s) = -D(s), \qquad D(Rs) = R\,D(s) \quad (w\ \mathrm{de\ fase\ zero})$$

O conjunto G = {I, P, R, PR} forma um grupo. A saída se transforma por ρ(P) = −I e ρ(R) = R. A média da rede sobre o grupo (operador de Reynolds) é:

$$\bar{f}(s) = \frac{1}{|G|}\sum_{g \in G} \rho(g)^{-1} f(g\,s) = \frac{1}{4}\left[f(s) - f(-s) + R\,f(Rs) - R\,f(-Rs)\right]$$

**Propriedades:**

- **Equivariância exata.** A média é exatamente equivariante, qualquer que seja f.
- **O erro não aumenta.** Como D é equivariante, a diferença da média para D é a média das diferenças transformadas. Como cada ρ(g) preserva a norma, a convexidade da norma ao quadrado dá a desigualdade abaixo. Ela vale quando a distribuição dos traços é invariante pelo grupo, o que o aumento de dados no treino garante aproximadamente. A igualdade só ocorre se f já for equivariante (Elesedy e Zaidi, 2021).

$$\mathbb{E}\,\|\bar{f}(s) - D(s)\|^2 \leq \mathbb{E}\,\|f(s) - D(s)\|^2$$

- **O que a média remove.** O treino com aumentos deixa a rede quase equivariante. A média remove a parte residual que não é, por exemplo a componente par na polaridade, (f(s) + f(−s))/2, que só carrega erro (repositório original, `EAGE/melhorias_lorena/componente_par.py`).
- **Custo e ressalva.** Custa 4 passagens da rede e nenhum treino. A simetria temporal é aproximada, porque a wavelet de campo não tem fase exatamente zero (cerca de +5°).

**O que citar.**

- A ideia geral é a média de aumentos no teste (test-time augmentation, TTA): rodar a rede em versões transformadas da entrada e tirar a média. Krizhevsky et al. (2012) já faziam a média sobre recortes e espelhamentos da imagem. Wang et al. (2019) dão uma formulação, e Shanmugam et al. (2021) estudam como agregar.
- A versão que garante a simetria exata é a média sobre o grupo (operador de Reynolds), discutida por Cohen e Welling (2016) e generalizada como "frame averaging" por Puny et al. (2022). Elesedy e Zaidi (2021) mostram que ela não piora o erro.
- Em sísmica, Han et al. (2025) usam TTA na marcação de fases de terremotos, com deslocamentos e filtros.
- O próprio Yang usa a inversão de polaridade e a inversão horizontal como aumento de dados no treino (nós implementamos esta como inversão do tempo). Isso deixa a rede só aproximadamente simétrica; a média no teste torna a simetria exata.
- Não encontramos trabalho de deconvolução que faça a média sobre polaridade e inversão do tempo na inferência. Escreva "to our knowledge", e não "for the first time".

Sugestão de frase: *"This is a form of test-time augmentation (Krizhevsky et al., 2012; Wang et al., 2019) restricted to the symmetry group of deconvolution, that is, a group average that makes the network exactly equivariant (Cohen and Welling, 2016; Puny et al., 2022)."*

## 10. Métricas e intervalos

**Correlação de Pearson** entre a predição x e a referência y:

$$r_{xy} = \frac{\sum_t (x_t - \bar{x})(y_t - \bar{y})}{\sqrt{\sum_t (x_t - \bar{x})^2\; \sum_t (y_t - \bar{y})^2}}$$

- **No sintético:** r por traço contra a refletividade verdadeira.
- **No poço:**
    - r contra a refletividade do perfil, no intervalo perfilado;
    - antes da correlação, a predição é deslocada pelo atraso da amarração entre o sintético do poço e a sísmica (regra "sintético × sísmica"); o mesmo atraso vale para todos os métodos e não usa nenhuma predição.
- **r filtrado:** os dois sinais passam por uma Ricker de 45 Hz antes da correlação. Mede o acerto só na banda que a sísmica contém. O r comum também cobra as frequências altas, que nenhum método recupera.
- **r por banda** (por exemplo, 5–15 Hz): os dois sinais passam por um filtro passa-banda. A banda de 5–15 Hz mede a baixa frequência, ou seja, as camadas espessas e a tendência.
- **Intervalos:**
    - nos poços, bootstrap circular em blocos de 100 ms (25 amostras), com 4.000 sorteios e intervalo de 90% da diferença (Künsch, 1989; Politis e Romano, 1992);
    - no sintético, bootstrap sobre peças de geologia (10 traços vizinhos no Marmousi);
    - não usamos valores-p.

## 11. Dados

- **Marmousi II** (Martin et al., 2006): 1.024 traços amostrados do modelo, refletividade em tempo a 4 ms, janela de 512 amostras a partir de 560 ms. Os primeiros 90% são de treino e os últimos 10% (103 traços) são de teste.
- **Marlim:**
    - sísmica 3D a 4 ms;
    - 4 poços: 1-BRSA-15, 6-BRSA-817 (sem sônico), 4-MLL-4 e 9-MLL-33D;
    - 3.500 traços a mais de 500 m dos poços, usados para estimar as wavelets;
    - nenhum poço entra no treino.
- **Overthrust** (Aminzadeh et al., 1997): uma linha do modelo SEG/EAGE, usada como teste de robustez com outra geologia.

## 12. Recortes e dimensões

**Onde a MLP entra e onde não entra.**

- **Antes do treino, uma vez só.** Os traços de campo são cortados em pedaços (topo e base de cada traço) e agrupados em regiões. A MLP estima uma wavelet para cada pedaço de cada traço, e as wavelets de cada região são promediadas. Assim se forma o banco de 64 wavelets locais.
- **No treino da PASDNet.** As wavelets do banco servem para montar os traços sintéticos e entram no termo físico da função de custo. A MLP não roda mais.
- **Na aplicação ao campo.** A PASDNet recebe o traço inteiro da janela (601 amostras) e devolve a refletividade. Ela não recebe wavelet nenhuma, nem local nem geral, e a MLP não roda. A rede é totalmente convolucional, então funciona com 601 amostras mesmo tendo sido treinada com 512; o traço é completado por reflexão até 608 amostras, múltiplo de 16. Com a simetria, são 4 passagens por traço.

A amostragem é de 4 ms em todos os dados.

| Etapa | Dado | Recorte | Quantidade |
|---|---|---|---|
| Wavelet estatística (Yang) | 3.500 traços do Marlim a mais de 500 m dos poços | janela de 1.900 a 4.300 ms (601 amostras), com janela de Hann | 1 wavelet de 129 amostras (512 ms), 43 Hz |
| Regiões | os mesmos 3.500 traços | k-means na posição (x, y) dos traços | 32 regiões, cerca de 109 traços cada em média |
| Wavelets locais (MLP colorida) | cada região | topo: 1.900–3.096 ms (300 amostras); base: 3.100–4.300 ms (301 amostras); cada pedaço com janela de Hann, centrado em 512 zeros | uma wavelet por pedaço de traço, promediada na região: 64 wavelets de 129 amostras |
| Wavelet média da MLP | os 3.500 traços | as 512 amostras centrais, 2.076–4.120 ms | 1 wavelet e as 16 dilatações dela |
| Frequência no tempo (Figs. 2 e 16) | os 3.500 traços | 4 janelas de 256 amostras (1.024 ms), com centros em 2.412, 2.872, 3.332 e 3.792 ms | só diagnóstico; não entra no treino |
| Treino da MLP colorida | sintéticos | janelas de 200 a 512 amostras, centradas em 512 zeros | 126.000 de treino e 6.000 de validação; 40 épocas |
| Treino da PASDNet | Marmousi II: 1.024 traços do modelo, 512 amostras (560–2.604 ms) | os primeiros 921 traços (90%) | 30.000 sintéticos (15.000 por receita na mista); com os aumentos, 90.000 por época; 1.000 de validação; 70 épocas |
| Receita B | os mesmos 921 traços | 4 cópias coloridas por traço, β de 0,25 a 1 | banco de 81 wavelets (contra 17 do Yang) |
| Teste no Marmousi (Tab. 1) | os últimos 103 traços, 512 amostras | 4 wavelets × 3 ruídos × 10 realizações | 3 treinos de cada rede |
| Aplicação nos poços (Tab. 2) | traços no caminho de cada poço | traço inteiro, 1.900–4.300 ms (601 amostras) | 1, 1, 2 e 49 traços: 1-BRSA-15, 6-BRSA-817, 4-MLL-4 e 9-MLL-33D (desviado) |

# Parte VI — Referências

Confira volume, páginas e DOI de cada referência antes de citar. As que estão marcadas com (verificar) eu cito de memória, com menos certeza dos detalhes.

- Aminzadeh, F., Brac, J. e Kunz, T. (1997). *3-D Salt and Overthrust Models*. SEG/EAGE 3-D Modeling Series, No. 1. SEG.
- Chai, X., Tang, G., Lin, K., Yan, Z., Gu, H., Peng, R., Sun, X. e Cao, W. (2021). Deep learning for multitrace sparse-spike deconvolution. *Geophysics*, 86(3), V207–V218.
- Chai, X., Wang, S., Yuan, S., Zhao, J., Sun, L. e Wei, X. (2014). Sparse reflectivity inversion for nonstationary seismic data. *Geophysics*, 79(3), V93–V105.
- Chen, H., Sacchi, M. D., Haghshenas Lari, H., Gao, J. e Jiang, X. (2023). Nonstationary seismic reflectivity inversion based on prior-engaged semisupervised deep learning method. *Geophysics*, 88. (verificar número e páginas no .bib)
- Cohen, T. e Welling, M. (2016). Group equivariant convolutional networks. *Proceedings of ICML*, PMLR 48, 2990–2999.
- Elesedy, B. e Zaidi, S. (2021). Provably strict generalisation benefit for equivariant models. *Proceedings of ICML*, PMLR 139. (verificar páginas)
- Gopen, G. D. e Swan, J. A. (1990). The science of scientific writing. *American Scientist*, 78(6), 550–558.
- Han, B., Tang, L., Ma, L., Kong, H. e Xiao, Z. (2025). Test-time augmentations and quality controls for improving regional seismic phase picking. *Sensors*, 25(23), 7238. doi:10.3390/s25237238.
- Kjartansson, E. (1979). Constant Q-wave propagation and attenuation. *Journal of Geophysical Research*, 84(B9), 4737–4748.
- Krizhevsky, A., Sutskever, I. e Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. *Advances in Neural Information Processing Systems 25*, 1097–1105.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241.
- Lancaster, S. e Whitcombe, D. (2000). Fast-track "coloured" inversion. *SEG Technical Program Expanded Abstracts*, 1572–1575. (verificar páginas)
- Margrave, G. F. (1998). Theory of nonstationary linear filtering in the Fourier domain with application to time-variant filtering. *Geophysics*, 63(1), 244–259. (verificar páginas)
- Margrave, G. F., Lamoureux, M. P. e Henley, D. C. (2011). Gabor deconvolution: Estimating reflectivity by nonstationary deconvolution of seismic data. *Geophysics*, 76(3), W15–W30.
- Martin, G. S., Wiley, R. e Marfurt, K. J. (2006). Marmousi2: An elastic upgrade for Marmousi. *The Leading Edge*, 25(2), 156–166.
- Mensh, B. e Kording, K. (2017). Ten simple rules for structuring papers. *PLoS Computational Biology*, 13(9), e1005619.
- Politis, D. N. e Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In R. LePage e L. Billard (eds.), *Exploring the Limits of Bootstrap*, Wiley, 263–270. (verificar)
- Puny, O., Atzmon, M., Ben-Hamu, H., Misra, I., Grover, A., Smith, E. J. e Lipman, Y. (2022). Frame averaging for invariant and equivariant network design. *ICLR*. arXiv:2110.03336. (verificar a lista de autores)
- Robinson, E. A. e Treitel, S. (1980). *Geophysical Signal Analysis*. Prentice-Hall.
- Ronneberger, O., Fischer, P. e Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*, LNCS 9351, 234–241.
- Rosa, A. L. R. e Ulrych, T. J. (1991). Processing via spectral modeling. *Geophysics*, 56(8), 1244–1251. (verificar)
- Saggaf, M. M. e Robinson, E. A. (2000). A unified framework for the deconvolution of traces of nonwhite reflectivity. *Geophysics*, 65(5), 1660–1676. doi:10.1190/1.1444854.
- Shanmugam, D., Blalock, D., Balakrishnan, G. e Guttag, J. (2021). Better aggregation in test-time augmentation. *Proceedings of ICCV*, 1214–1223. (verificar páginas)
- Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W. e Abbeel, P. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. *IEEE/RSJ IROS*, 23–30.
- Velis, D. R. (2008). Stochastic sparse-spike deconvolution. *Geophysics*, 73(1), R1–R9. doi:10.1190/1.2790584.
- Walden, A. T. e Hosken, J. W. J. (1985). An investigation of the spectral properties of primary reflection coefficients. *Geophysical Prospecting*, 33(3), 400–435.
- Wang, G., Li, W., Aertsen, M., Deprest, J., Ourselin, S. e Vercauteren, T. (2019). Aleatoric uncertainty estimation with test-time augmentation for medical image segmentation with convolutional neural networks. *Neurocomputing*, 335, 34–45. doi:10.1016/j.neucom.2019.01.103.
- Wu, H.-Z., Fu, L.-Y. e Meng, X.-H. (2007). Blind deconvolution of seismic signals with non-white reflectivities. *Exploration Geophysics*, 38(4), 235–241. doi:10.1071/EG07029.
- Yang, Y., Wang, Z., Liu, N., Zhang, Y., Liu, R. e Gao, J. (2025). Seismic resolution enhancement using physics-assisted seismic deconvolution network and domain adaptation. *Geophysics*, 90(3), R113–R125.
- Yilmaz, Ö. (2001). *Seismic Data Analysis*. SEG.
- **Copie do .bib do paper anterior:** Santos et al. (2024), `santos2024automatic`, a MLP de wavelet; o próprio paper anterior da U-Net+FiLM, se já foi submetido ou publicado; e, se usar, `xu2025frequency` e `anjom2024machine`.

# Parte VII — Arquivos do projeto

Tudo está na pasta `EAGE PAPER`, ao lado do repositório `Seismic-Deconvolution`. Os comandos rodam a partir da raiz dela.

| O quê | Arquivo |
|---|---|
| Visão geral e como rodar | `README.md` |
| Resultados e ressalvas | `resultados/resultados.md` |
| PASDNet: rede, perda, treino, inferência e simetria (`group_average`) | `codigo/pasdnet.py` |
| Wavelets: dilatação, banco do Yang, estatística, não estacionária | `codigo/wavelets.py` |
| Receitas de treino (yang e misto) | `codigo/dados.py` |
| MLP colorida (retreino) | `codigo/mlp.py` |
| Nosso banco de wavelets (64 locais e a média) | `codigo/bancos.py` |
| Treino das duas redes | `codigo/treinar.py` |
| Teste no Marmousi (Tab. 1 e Fig. 2) | `codigo/marmousi.py` |
| Poços do Marlim (Tab. 2, incluindo 5–15 Hz) | `codigo/pocos.py` |
| Figuras 12, 13, 16 e 17 | `codigo/figuras.py` |
| Fluxograma e arquitetura (14 e 15) | `codigo/esquemas.py` |
| Figura didática | `codigo/didatico.py` |
| Este guia | `guia/guia_paper.md` e `guia/gerar_guia.py` |
| Resumo do artigo do Yang | `guia/resumo_pasdnet_2025.md` |
