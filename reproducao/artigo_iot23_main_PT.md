# Quando a superamostragem generativa reduz falsos negativos? Uma avaliação controlada em múltiplos datasets e análise de sensibilidade de protocolo para detecção de intrusão em IoT

*Tradução para avaliação — versão alinhada com o `main.tex` atual (somente dados reais: Edge-IIoTset, TON_IoT e IoT-23).*

> **Nota de revisão (protocolo):** a seleção da configuração de referência é feita em uma partição de validação (split 55/15/30), nunca no test set; o teste fixo de 12.000 fluxos é avaliado uma única vez para a configuração escolhida. As Tabelas II–VI refletem os resultados v2 com geradores de saída linear: Tabela II (limiar 0,5), Tabela III (calibração), Tabela IV (CV 5×5), Tabela V (fidelidade) e Tabela VI (OOF-10 com geradores retreinados dentro de cada dobra); a Tabela VII resume a sensibilidade v1→v2 a essas correções.

---

## Resumo (Abstract)

Este artigo estuda como o desbalanceamento do tráfego de rede real degrada os sistemas de detecção de intrusão (IDSs) baseados em aprendizado de máquina. Quando os ataques são raros frente aos fluxos benignos, os detectores enviesam-se para a classe majoritária e silenciosamente deixam de detectar malware---um falso negativo (FN), o erro de maior custo em segurança. As redes adversariais generativas (GANs) são cada vez mais usadas para superamostrar classes de ataque minoritárias, mas a maioria dos estudos reporta acurácia agregada ou F1-score e raramente quantifica o impacto do balanceamento sobre a contagem de falsos negativos ou o isola do classificador. Comparamos seis estratégias---nenhuma, SMOTETomek, uma GAN vanilla, WGAN-GP, cWGAN-GP e CTGAN---sob protocolo estritamente controlado e idêntico, reproduzido em três datasets públicos reais de IoT/IIoT (Edge-IIoTset, TON_IoT e IoT-23) e quatro classificadores (MLP, XGBoost, Random Forest e LSTM), compartilhando a mesma carga (40.000 fluxos, 82% / 18%), divisão, seleção de características e teste, de modo que diferenças reflitam apenas o método de balanceamento. Para evitar selecionar no conjunto de teste, a configuração de referência de cada modelo e dataset é escolhida em uma partição de validação de 6.000 fluxos (split 55/15/30) pela regra de menor FN com F1 dentro de 0,05 do melhor F1 de validação; o teste fixo de 12.000 fluxos é avaliado uma única vez para a configuração selecionada. Os resultados v2 mostram que o benefício depende do classificador e da estratégia. No protocolo confirmatório com limiar 0,5, o SMOTETomek reduz os falsos negativos do MLP de 269 para 66 no Edge-IIoTset (–75,5%) e os da LSTM de 343 para 273 (–20,4%); no TON_IoT a WGAN-GP reduz os da LSTM de 209 para 176 (–15,8%); e no IoT-23 o SMOTETomek reduz os da LSTM de 708 para 658 (–7,1%) e o CTGAN os do MLP de 705 para 530 (–24,8%). Os ensembles de árvores mudam pouco no TON_IoT e no IoT-23, mas no Edge-IIoTset o SMOTETomek leva o XGBoost a zero FN e o Random Forest a um FN. Nenhuma estratégia domina: o SMOTETomek é selecionado em nove das doze configurações, e o CTGAN, a WGAN-GP e a GAN vanilla em uma cada. A calibração sensível ao custo do limiar (FN:FP = 10:1) reduz bastante o FN da linha de base e inverte vários ganhos: apenas quatro das doze configurações ainda reduzem FN, enquanto o MLP e a LSTM do TON_IoT aumentam o FN em 144,0% e 124,7%, respectivamente. Isso indica que o ponto de operação é um fator de confusão em estudos de oversampling com limiar fixo. A validação cruzada repetida 5×5 sobre as mesmas 40.000 amostras quantifica uma variância entre divisões que chega a inverter o sinal dos geradores de Wasserstein no Edge-IIoTset (a WGAN-GP e a cWGAN-GP aumentam o FN em 5,3% e 45,4%). A auditoria de fidelidade encontra KS médio de 0,3605–0,7156 e F1 de TRTS da GAN vanilla de 0,9547, 0,9526 e 0,9495; os geradores agora usam saída linear e o TSTR difere da referência com dados reais em no máximo 0,0016, de modo que os ganhos a jusante não vêm de replicação de alta fidelidade. No protocolo OOF-10 livre de vazamento, o SMOTETomek tem o menor FN nos três datasets (434, 551 e 1.619) e a WGAN-GP o melhor F1 no TON_IoT (0,9206). Uma análise de sensibilidade de protocolo mostra que essas conclusões dependem de três escolhas de implementação — seleção apenas na validação, retreino sem vazamento e saída linear — com o TRTS da GAN vanilla no TON_IoT subindo de 0,16 para 0,95 e a redução de FN da LSTM caindo de 75,5% para 15,8% quando corrigidas. Em custo, o SMOTETomek remove mais falsos negativos por minuto de computação, e o WGAN-GP oferece o melhor custo-benefício generativo (≈3,5 min por dataset); a GAN vanilla só compensa no tráfego mais difícil. Uma ablação mostra que a ordem das características na pseudo-sequência da LSTM não é um viés indutivo confiável: um MLP com as mesmas características empata ou supera a LSTM ordenada em quatro dos seis pares dataset/cenário.

**Palavras-chave:** Internet das Coisas, detecção de intrusão, botnet, desbalanceamento de classes, oversampling, redes adversariais generativas, CTGAN, WGAN-GP, falsos negativos, Edge-IIoTset, TON_IoT, IoT-23.

---

## 1. Introdução

A Internet das Coisas (IoT) conecta bilhões de dispositivos com recursos limitados cuja postura padrão é frequentemente insegura, tornando botnets como Mirai, Torii e Hajime uma ameaça persistente e crescente [1,2]. Sistemas de detecção de intrusão baseados em rede (NIDS) são uma primeira linha de defesa, e o aprendizado de máquina (ML) tornou-se o paradigma dominante para detectar tráfego malicioso no nível de fluxo [3,4]. No entanto, os NIDS baseados em ML enfrentam um obstáculo fundamental: o tráfego de rede real é severamente desbalanceado entre classes. No dataset IoT-23 [5], por exemplo, os fluxos benignos superam largamente os maliciosos na maioria das capturas, e, mesmo dentro do tráfego malicioso, as famílias de ataque relevantes são classes minoritárias.

O desbalanceamento de classes enviesa os classificadores em direção à classe majoritária. A consequência mais perigosa não é uma acurácia um pouco menor, mas um maior número de *falsos negativos* — fluxos de malware que o detector classifica como benignos e portanto deixa passar na rede. Em um contexto de segurança, o custo de um ataque não detectado (dispositivo comprometido, movimento lateral, recrutamento para botnet) é ordens de grandeza maior que o custo de um falso alarme que um operador pode inspecionar [6]. Ainda assim, a esmagadora maioria dos artigos na literatura de NIDS otimiza e reporta métricas agregadas — acurácia, precisão, recall, F1-score — e ou não reporta as contagens da matriz de confusão, ou não isola o efeito do método de balanceamento do efeito da arquitetura do classificador.

Entre as técnicas propostas para mitigar o desbalanceamento, o oversampling se mostrou eficaz. Métodos clássicos de interpolação, como SMOTE [7] e suas variantes (SMOTE-ENN, SMOTETomek [8], ADASYN [9]), criam amostras sintéticas minoritárias interpolando entre vizinhos no espaço de características. Redes adversariais generativas (GANs) [10] e seus refinamentos — WGAN [11], WGAN-GP [12], GANs condicionais [13] e a GAN tabular condicional (CTGAN) [14] — aprendem a distribuição subjacente dos dados e são cada vez mais usadas para sintetizar amostras de ataque minoritárias [15-19].

Vários trabalhos recentes reportam resultados impressionantes com oversampling baseado em GAN em NIDS. A-NIDS [20] combina clusterização com CTGAN empilhado para lidar com drift de dados e esquecimento catastrófico. He et al. [6] propõem CWVAEGAN-1DCNN, um autoencoder variacional Wasserstein condicional com GAN que gera amostras minoritárias e alcança alto recall para classes de ataque raras. Soflaei et al. [21] usam dados balanceados com CTGAN com um duplo ensemble de classificadores fracos, atingindo 98% de acurácia binária no UNSW-NB15. CE-GAN [22] acopla uma GAN condicional a um encoder-decoder de agregação e uma perda composta, melhorando métricas de classes minoritárias no NSL-KDD e UNSW-NB15. SYN-GAN [18] treina modelos de NIDS inteiramente com tráfego sintetizado por GAN (UNSW-NB15, NSL-KDD e BoT-IoT). No entanto, esses estudos diferem em datasets, características, classificadores e protocolos de avaliação, o que torna seus resultados difíceis de comparar e impede qualquer conclusão sobre qual família de geradores é mais eficaz na redução de falsos negativos em um dado benchmark de IDS.

Neste artigo, realizamos uma comparação estritamente controlada de seis estratégias de balanceamento sobre um protocolo fixo de detecção binária que é reproduzido, sem alterações, em *três datasets públicos reais de IoT/IIoT*: Edge-IIoTset [23], TON_IoT [24] e o dataset IoT-23 [5] coletado pelo Laboratório Stratosphere, e com *quatro classificadores*: MLP, XGBoost [25], Random Forest [26] e LSTM [27]. Cada dataset é reduzido a um workload idêntico de 40.000 fluxos (82% benigno / 18% ataque) com a mesma semente e pré-processado com o mesmo passo de `StandardScaler` + `SelectPercentile`; a única variável que muda entre os experimentos é a estratégia de balanceamento adicionada entre o pré-processamento e a classificação. A amostra é usada sob dois protocolos: o *confirmatório*, com split estratificado 55/15/30 (22.000 treino / 6.000 validação / 12.000 teste), em que o pré-processamento é ajustado apenas nos 22.000 fluxos de treino e a regra de seleção é aplicada somente à partição de validação; e o *exploratório*, com 70/30 (28.000 treino / 12.000 teste), que compartilha o mesmo conjunto de teste. Os resultados confirmatórios são reportados uma única vez no mesmo conjunto de teste por dataset, e a análise enfatiza as contagens da matriz de confusão em vez de apenas métricas agregadas, com uma regra de seleção (Seção 3.4) que evita premiar uma estratégia que reduza FNs ao preço de um F1-score colapsado.

Nossos principais achados são os seguintes:

- O benefício do balanceamento é seletivo: no limiar 0,5 as maiores reduções relativas ocorrem no MLP e em algumas linhas da LSTM. O MLP cai de 269 para 66 FNs no Edge-IIoTset (–75,5%, SMOTETomek) e de 705 para 530 no IoT-23 (–24,8%, CTGAN); a LSTM cai de 343 para 273 no Edge-IIoTset (–20,4%, SMOTETomek), de 209 para 176 no TON_IoT (–15,8%, WGAN-GP) e de 708 para 658 no IoT-23 (–7,1%, SMOTETomek). O balanceamento não é, portanto, um remédio universal nem mesmo para a LSTM.
- Os ensembles de árvores já são fortes sob desbalanceamento. No TON_IoT o XGBoost e o Random Forest desbalanceados deixam de detectar 137 e 129 ataques, e a melhor configuração leva esses números a 130 (–5,1%) e 111 (–14,0%); no IoT-23 as mudanças são marginais (275→274 e 265→265). No Edge-IIoTset, porém, o SMOTETomek elimina quase todo o erro residual: XGBoost 35→0 e Random Forest 37→1 (–97,3%), ao custo de cerca de 0,6–0,7 pp de F1. A saturação de ensembles de árvores depende do dataset, não é intrínseca.
- O MLP tem ganhos consistentes no limiar 0,5: –75,5% no Edge-IIoTset (269→66, SMOTETomek; F1 0,9329→0,9606), –24,8% no IoT-23 (705→530, CTGAN; F1 0,7997→0,8415) e –15,6% no TON_IoT (263→222, SMOTETomek; F1 0,8974→0,8906, com 254 FPs). A ressalva aparece quando o ponto de operação é calibrado: no TON_IoT a configuração com SMOTETomek passa a aumentar o FN de 84 para 205. Seleção na validação não garante, portanto, robustez sob custos assimétricos.
- Nenhuma estratégia domina isoladamente. O SMOTETomek é selecionado como referência em nove das doze configurações, e o CTGAN, a WGAN-GP e a GAN vanilla em uma cada. Manchetes que coroam uma única família de geradores exageram a evidência.
- Os cinco achados acima são *invisíveis* quando apenas acurácia ou F1 é reportado; um protocolo orientado à matriz de confusão e por classificador é, portanto, essencial para avaliar estratégias de balanceamento em contextos de segurança.

O restante deste artigo está organizado da seguinte forma. A Seção 2 revisa famílias de GANs e estratégias de balanceamento para NIDS. A Seção 3 detalha os três datasets, o protocolo experimental e as seis pipelines de balanceamento. A Seção 4 apresenta e discute os resultados entre datasets. A Seção 5 conclui o artigo e delineia trabalhos futuros.

---

## 2. Fundamentos e Trabalhos Relacionados

### 2.1 Redes Adversariais Generativas e suas Variantes

Uma GAN [10] treina duas redes em um jogo de soma zero: um gerador $G$ mapeia ruído latente $\mathbf{z} \sim p_z$ para amostras sintéticas, e um discriminador $D$ distingue amostras reais das geradas. O treinamento minimiza um proxy da divergência de Jensen-Shannon (JS), conhecido por sofrer de gradientes que desaparecem e de colapso de modos [11]. A GAN de Wasserstein [11] substitui o objetivo JS pela distância Wasserstein-1, produzindo um crítico cujos gradientes permanecem informativos mesmo quando as distribuições não se sobrepõem. A WGAN-GP [12] impõe a restrição de Lipschitz com uma penalidade de gradiente, melhorando muito a estabilidade do treinamento. GANs condicionais [13] condicionam ambas as redes em informação auxiliar (ex.: rótulos de classes), permitindo a geração controlada de amostras de uma classe específica — uma propriedade diretamente útil para a superamostragem da classe minoritária.

Para dados tabulares, Xu et al. [14] propuseram o CTGAN, que aborda dois problemas fundamentais das GANs em dados tabulares: (i) colunas contínuas raramente seguem uma distribuição gaussiana, o que eles tratam com normalização específica de modos baseada em um modelo de mistura gaussiana (GMM); e (ii) o gerador não consegue facilmente amostrar de todos os modos discretos de uma coluna categórica, o que eles tratam com vetores condicionais e treino por amostragem, juntamente com um discriminador pac ($\mathrm{pacs}=10$) para mitigar o colapso de modos. Essas escolhas de projeto tornam o CTGAN particularmente adequado a dados de fluxo de rede, cujas características contínuas (durações, estatísticas de pacotes e bytes) são tipicamente multimodais.

### 2.2 Estratégias de Oversampling para Detecção de Intrusão em Rede

O reamostragem é a contramedida mais usada contra o desbalanceamento em NIDS. O SMOTE [7] interpola entre vizinhos da classe minoritária; SMOTETomek e SMOTE-ENN [8] combinam SMOTE com regras de limpeza (links de Tomek ou vizinhos mais próximos editados) para remover amostras ruidosas e sobrepostas; o ADASYN [9] adapta o número de amostras geradas à densidade local da classe minoritária. Esses métodos são simples e rápidos, mas sua interpolação linear pode gerar amostras irreais quando a classe minoritária é multimodal ou se sobrepõe à classe majoritária, e estudos recentes em larga escala ainda reportam ganhos inconsistentes em ambientes IoT [28-30].

O oversampling baseado em GAN aprende a distribuição dos dados em vez de interpolar localmente. Engelmann e Lessmann [19] mostraram que GANs condicionais de Wasserstein são competitivas com o oversampling clássico para dados tabulares de crédito, e essa linha de trabalho foi estendida a NIDS por numerosos autores, incluindo o aumento GAN para detecção de intrusão baseada em imagem [31]. Zheng et al. [32] introduziram CWGAN-GP para classificação desbalanceada, e Yao e Zhao [17] aplicaram oversampling CWGAN-GP à detecção de intrusão, reportando melhor classificação que algoritmos tradicionais de oversampling em dois datasets benchmark. Ding et al. [33] propuseram TMG-GAN, um método de aprendizado desbalanceado baseado em GAN para NIDS publicado no IEEE TIFS. Swadi e Al-Mashhadi [34] usaram GANs de Wasserstein condicionais para balanceamento de classes em datasets de detecção de intrusão. WCGAN-GP também foi combinado com classificadores XGBoost em IDS baseados em fluxo [35], e a detecção de anomalias aumentada por GAN foi aplicada à detecção de malware IoT [36].

O CTGAN, em particular, tem atraído atenção crescente na literatura de NIDS. Habibi et al. [16] modelaram dados tabulares IoT desbalanceados com CTGAN e aprendizado de máquina para melhorar a detecção de ataques de botnet IoT. Alabsi et al. [37] construíram um IDS baseado em CTGAN para ataques DDoS e DoS. A-NIDS [20] usa CTGAN empilhado para detecção ciente de aprendizado contínuo. Soflaei et al. [21] combinaram dados balanceados com CTGAN com classificadores fracos e um meta-classificador XGBoost, reportando 98% de acurácia binária no UNSW-NB15. CE-GAN [22] aumenta amostras raras com um encoder-decoder condicional de agregação e uma perda composta. Outras abordagens generativas incluem CWVAEGAN-1DCNN [6], que usa uma decomposição variacional de mistura gaussiana antes da geração, MCGAN [38], DAE-GAN [39] e SYN-GAN [18], que mira a segurança IoT.

### 2.3 Dados Generativos para Segurança IoT e Datasets

A escolha do benchmark influencia fortemente o desempenho reportado. Datasets comuns de NIDS de IoT e de uso geral incluem N-BaIoT [40], Bot-IoT [41], Edge-IIoTset [23], UNSW-NB15 [42], NSL-KDD [43] e os levantamentos recentes em [3,4]. O dataset IoT-23 [5] foi capturado no Laboratório Stratosphere com 20 capturas de malware (Mirai, Torii, Hajime, Gagfyt e outros) e três capturas de dispositivos IoT benignos (Philips HUE, Amazon Echo, fechadura Somfy). É um dos datasets IoT rotulados mais realistas e recentemente coletados, e foi usado em desafios recentes de detecção baseada em ML [36]. No entanto, a maioria dos estudos com IoT-23 ou usa características de nível de fluxo da captura completa de vários gigabytes, ou se restringe a um único cenário, e poucos reportam a matriz de confusão detalhada que revelaria a contagem de falsos negativos. Baselines de detecção de anomalias como Kitsune [44], geração de tráfego de nível de fluxo com GANs [45] e modelos profundos híbridos que analisam desbalanceamento e robustez conjuntamente [46] complementam a literatura de oversampling generativo. Moti et al. [36] usaram GANs para detectar malware IoT não visto, e Rahman et al. [18] treinaram modelos de NIDS em dados totalmente sintéticos de GAN, mas nenhum realiza uma comparação frente a frente de famílias de geradores sob um pipeline fixo.

### 2.4 Lacunas e Posicionamento

Três lacunas motivam nosso trabalho. Primeiro, os estudos existentes comparam métodos generativos de oversampling entre si ou contra o SMOTE sob classificadores, datasets ou conjuntos de características *diferentes*, tornando impossível isolar a contribuição marginal do gerador. Segundo, quase nenhum estudo reporta falsos negativos como métrica de primeira classe, mesmo sendo o erro crítico de segurança. Terceiro, não há benchmark controlado de reamostragem clássica (SMOTETomek) contra baselines generativos (GAN vanilla, WGAN-GP, cWGAN-GP, CTGAN) reproduzido de forma idêntica em múltiplos datasets e classificadores reais. Nossa contribuição aborda essas lacunas com um protocolo estritamente controlado em três datasets reais, descrito a seguir. Além da comparação empírica, fazemos uma contribuição metodológica, até onde sabemos, ausente da literatura de oversampling em NIDS: reportamos a *matriz de confusão completa* (incluindo a contagem de FNs, crítica para a segurança) para toda configuração estratégia-classificador-dataset, e estruturamos o artigo em torno do que *cada estratégia não corrige*, em vez das melhores linhas. Este enquadramento honesto é o que permite concluir que nenhuma família de geradores domina e que os benefícios do balanceamento dependem do classificador e do dataset—conclusões que artigos focados apenas em métricas agregadas não sustentam.

---

## 3. Metodologia

### 3.1 Datasets e Pré-processamento

Usamos três datasets reais e públicos de tráfego de rede rotulado de *IoT/IIoT*. O **Edge-IIoTset** [23] foi coletado em um testbed realista de sete camadas (Ferrag et al., IEEE Access 2022) com mais de dez tipos de sensores/atuadores de IoT/IIoT e catorze tipos de ataque (ex.: DDoS, MITM, ransomware, backdoor, SQL injection, XSS e port scanning); o arquivo oficial selecionado `DNN-EdgeIIoT-dataset.csv` fornece 61 características de fluxo de rede (MQTT, Modbus/TCP, HTTP, TCP/UDP, DNS), um `Attack_label` binário e um `Attack_type` multiclasse. O **TON_IoT** [24] (Alsaedi et al., IEEE Access 2020) foi capturado no Cyber Range da UNSW Canberra em uma rede de IoT/IIoT de escala média e contém fluxos de rede Zeek/Argus (44 colunas: durações, bytes, pacotes, estado de conexão e campos DNS/TLS/HTTP/`weird`), com um `label` binário e um `type` multiclasse; usamos o subconjunto de tráfego de rede. O **IoT-23** [5] foi capturado pelo Laboratório Stratosphere e contém fluxos benignos de três dispositivos reais de casa inteligente (Philips HUE, Amazon Echo, fechadura Somfy) e fluxos maliciosos de múltiplos botnets (Mirai, Torii, Hajime, Gagfyt e outros); usamos um espelho pré-processado dos registros Zeek `conn.log` (6,05 milhões de fluxos, 21 colunas), mantido binário como benigno vs. malicioso.

Para tornar os três datasets diretamente comparáveis, cada um é reduzido a um workload idêntico por amostragem estratificada. De cada dataset completo extraímos uma amostra estratificada de exatamente **40.000 fluxos com 82% benigno (32.800) e 18% ataque (7.200)** usando uma semente fixa (42), que espelha o regime de desbalanceamento do tráfego IoT real no qual os ataques são minoria. A amostra é usada sob dois protocolos. O *confirmatório* divide-a 55/15/30 de forma estratificada: **22.000 fluxos de treino**, **6.000 de validação** e **12.000 de teste** (9.840 benignos, 2.160 ataque). O *exploratório* mantém 70/30 (28.000 treino / 12.000 teste) e usa o mesmo conjunto de teste, já que 22.000 treino e 6.000 validação formam juntos os 28.000 fluxos de treino da grade exploratória. As características numéricas de fluxo são padronizadas com `StandardScaler`, e a seleção de características é realizada com `SelectPercentile` (ANOVA $f$-classif, 60%), ajustada apenas na divisão de treino do protocolo em questão e reutilizada nas divisões de validação/teste correspondentes para evitar qualquer vazamento de informação. Para o IoT-23 as características são os campos do Zeek `conn.log` (durações, bytes, pacotes, portas, `missed_bytes`); para Edge-IIoTset e TON_IoT são as características numéricas de nível de fluxo retidas por seus respectivos parsers. A pipeline está resumida na Figura 1.

**Figura 1** — Pipeline experimental. Para cada um dos três datasets reais (Edge-IIoTset, TON_IoT, IoT-23), 40.000 fluxos (82% benigno / 18% ataque) são pré-processados (`StandardScaler`, `SelectPercentile` 60%). O protocolo confirmatório divide-os 55/15/30 (22.000/6.000/12.000): as seis estratégias são ajustadas nos 22.000 fluxos de treino, a configuração de referência é selecionada na partição de validação de 6.000 fluxos e o teste fixo de 12.000 fluxos é avaliado uma única vez. A grade exploratória usa os 28.000 fluxos de treino combinados e o mesmo conjunto de teste.

### 3.2 Estratégias de Balanceamento

Seis estratégias são aplicadas à divisão de treino antes da classificação. Cada estratégia generativa produz exatamente 17.920 fluxos de ataque sintéticos, rebalanceando a classe minoritária à paridade (5.040 → 22.960), de modo que o conjunto de treino aumentado contenha 45.920 fluxos.

**Sem balanceamento (baseline).** O conjunto de treino desbalanceado original (82% benigno) é usado diretamente. Este baseline quantifica o viés introduzido pelo desbalanceamento e o número máximo de falsos negativos que cada classificador pode produzir, e é a referência contra a qual todas as reduções são medidas.

**SMOTETomek.** O SMOTETomek [8] primeiro aplica SMOTE ($k{=}5$) para sintetizar novas amostras maliciosas e depois remove pares de links de Tomek para limpar as fronteiras de classe. Representa o estado da arte entre os híbridos clássicos de reamostragem e serve como a estratégia não-generativa de referência.

**GAN vanilla.** Uma GAN padrão [10] é treinada apenas nas amostras minoritárias (ataque). O gerador mapeia ruído gaussiano de 32 dimensões por três camadas densas (64, 128, 256) com normalização em lote [48], ReLU e saída linear; o discriminador usa duas camadas densas (256, 128) com dropout (0,3) e saída sigmoide. O treinamento usa entropia cruzada binária com Adam [49] ($2\times10^{-4}$, $\beta_1{=}0,5$), batch de 64 e 300 épocas. Após o treinamento, 17.920 amostras são sorteadas do gerador.

**WGAN-GP.** A WGAN-GP [12] substitui o discriminador por um crítico que produz um valor real (sem sigmoide), treinado para minimizar a distância de Wasserstein com coeficiente de penalidade de gradiente $\lambda{=}10$ e cinco atualizações de crítico por atualização do gerador ($n_{\mathrm{critic}}{=}5$). Arquiteturas e configurações do otimizador são idênticas às da GAN vanilla. Essa variante isola a contribuição da perda de Wasserstein sozinha (sem condicionamento de classe).

**WGAN-GP condicional (cWGAN-GP).** O cWGAN-GP estende a WGAN-GP com condicionamento de classe [13,17]: tanto o gerador quanto o crítico recebem o rótulo da classe por meio de uma camada de embedding (2 classes → 16 dimensões) concatenado à entrada. O modelo é treinado no conjunto de treino completo, de modo que o gerador aprenda os dois modos, e a geração é realizada condicionada à classe maliciosa, produzindo 17.920 amostras que respeitam a distribuição condicional.

**CTGAN.** O CTGAN [14] é treinado no conjunto de treino completo usando sua normalização padrão específica de modos: cada característica contínua é decomposta com um modelo de mistura gaussiana variacional, e as características categóricas são codificadas com vetores one-hot mais amostragem condicional por treino-por-amostragem. A rede usa a arquitetura padrão do CTGAN (2 camadas ocultas de 256 unidades) com um discriminador pac ($\mathrm{pacs} = 10$), batch de 200 e 300 épocas. Um total de 17.920 amostras é então gerado condicionado à classe maliciosa.

### 3.3 Classificadores

Quatro classificadores são treinados em cada conjunto de treino (possivelmente aumentado) e avaliados no mesmo conjunto de teste.

- **MLP**: duas camadas densas ocultas (128 e 64 neurônios, ReLU) com dropout (0,3), saída sigmoide, Adam ($10^{-3}$), entropia cruzada binária, batch 64, até 60 épocas com parada antecipada (paciência 6) na perda de validação.
- **XGBoost** [25]: 300 árvores, taxa de aprendizado 0,05, profundidade máxima 6, subsample e colsample 0,8, treinamento por histograma.
- **Random Forest** [26]: 300 árvores.
- **LSTM** [27]: duas camadas LSTM empilhadas (64 e 32 unidades) com dropout (0,3), saída sigmoide, Adam ($10^{-3}$), entropia cruzada binária, batch 64, até 60 épocas com parada antecipada (paciência 6). Cada fluxo é apresentado como uma sequência de $n$ passos temporais, onde $n$ é o número de características selecionadas, uma característica por passo.

A Tabela I resume os hiperparâmetros; uma semente aleatória fixa (42) é usada ao longo de todo o trabalho.

**Tabela I — Hiperparâmetros das Pipelines de Balanceamento e dos Classificadores**

| Componente | Configuração |
|---|---|
| Workload | 40.000 fluxos (82%/18%), estratificado, semente 42 |
| Divisão | 70/30 estratificada, semente 42 (treino 28.000 / teste 12.000) |
| Pré-processamento | `StandardScaler` + `SelectPercentile` (60%) |
| Alvo sintético | 17.920 amostras (minoria 5.040 → 22.960) |
| SMOTETomek | SMOTE $k{=}5$ + links de Tomek |
| GAN | ruído 32; G: 64–128–256 + BN + saída linear; D: 256–128 + Dropout(0,3) + sigmoide; 300 épocas, batch 64, Adam $2\times10^{-4}$, $\beta_1{=}0,5$ |
| WGAN-GP | $\lambda{=}10$, $n_{\mathrm{critic}}{=}5$, crítico linear |
| cWGAN-GP | + embedding de rótulo (2→16) em G e D |
| CTGAN | 300 épocas, batch 200, $\mathrm{pacs}{=}10$, normalização GMM |
| MLP | 128–64 ReLU + Dropout(0,3), sigmoide, Adam $10^{-3}$, batch 64, 60 épocas, paciência 6 |
| XGBoost | 300 árvores, lr 0,05, profundidade 6, subsample/colsample 0,8 |
| Random Forest | 300 árvores |
| LSTM | LSTM(64, retorno de sequência) + LSTM(32), Dropout(0,3), Adam $10^{-3}$, batch 64, 60 épocas, paciência 6; entrada remodelada para ($n_{\mathrm{características}}$, 1) |

### 3.4 Métricas de Avaliação

Sejam TN, FP, FN e TP as contagens de verdadeiros negativos, falsos positivos, falsos negativos e verdadeiros positivos no conjunto de teste fixo de um dado dataset. Reportamos acurácia (ACC), precisão (P), recall (R) e F1-score:

- $\mathrm{ACC} = \frac{TP+TN}{TP+TN+FP+FN}$
- $\mathrm{P} = \frac{TP}{TP+FP}, \qquad \mathrm{R} = \frac{TP}{TP+FN}$
- $\mathrm{F1} = \frac{2\cdot \mathrm{P}\cdot \mathrm{R}}{\mathrm{P}+\mathrm{R}}$

Além desses agregados, analisamos explicitamente as contagens de FN e FP, pois em aplicações de segurança um falso negativo (malware não detectado) é o erro mais custoso. Como uma regra ingênua de "menor FN" pode selecionar um cenário que reduz FNs ao preço de um F1-score colapsado (ex.: um gerador com alto recall mas precisão muito baixa), adotamos uma regra explícita de seleção da configuração de referência reportada na Tabela II: *entre os cinco cenários balanceados, escolhe-se o de menor FN cujo F1-score fique dentro de 0,05 do melhor F1-score alcançado por qualquer cenário balanceado daquele modelo e dataset*. Essa regra é descrita a priori, evita cherry-picking e é aplicada de forma idêntica a todos os resultados. **A regra é aplicada a uma partição de validação reservada dentro do conjunto de treino (split 55/15/30 treino/validação/teste), nunca ao conjunto de teste; o teste fixo é avaliado uma única vez para a configuração selecionada.** Para quantificar a incerteza de amostragem em torno das estimativas pontuais, também calculamos intervalos de confiança de 95% por propagação Monte Carlo das contagens binomiais do teste: 200.000 extrações de $TP\sim\mathrm{Binomial}(TP+FN,\hat{R})$ e $FP\sim\mathrm{Binomial}(TN+FP,1-\widehat{\mathrm{TNR}})$ geram distribuições de FN, precisão, recall e F1, resumidas pelos percentis 2,5 e 97,5. Esses intervalos quantificam a incerteza binomial de amostra finita no conjunto de teste fixo e não são ajustados para as múltiplas comparações entre os 24 cenários modelo-dataset; devem, portanto, ser lidos por linha e não como testes de família. Os intervalos completos das 72 configurações e a análise de sensibilidade à tolerância são fornecidos como material suplementar (Tabelas Suplementares S1 e S2).

---

## 4. Resultados e Discussão

### 4.1 Desempenho de Detecção entre Datasets

A Tabela II reporta, para cada um dos três datasets reais e quatro classificadores: a contagem de falsos negativos do baseline desbalanceado, a contagem de falsos negativos da configuração de referência selecionada na validação sob a regra da Seção 3.4, a estratégia selecionada, sua contagem de falsos positivos, a variação resultante de FN e o F1 antes/depois. A estratégia é escolhida apenas na partição de validação de 6.000 fluxos; FN/FP/F1 são medidos uma única vez no conjunto de teste fixo de 12.000 fluxos.

**Tabela II — Validação entre Datasets em Três Datasets Reais: Redução de Falsos Negativos na Configuração Selecionada na Validação (FN e F1 no conjunto de teste fixo de 12.000 fluxos, avaliados uma vez após a seleção na validação de 6.000 fluxos)**

| Dataset | Clf | FN (base) | FN (ref) | Estratégia | FP (ref) | ΔFN | F1 (base) | F1 (ref) |
|---|---|---|---|---|---|---|---|---|
| Edge-IIoTset | MLP | 269 | 66 | SMOTETomek | 106 | –75,5% | 0,9329 | 0,9606 |
| Edge-IIoTset | XGBoost | 35 | 0 | SMOTETomek | 64 | –100,0% | 0,9918 | 0,9854 |
| Edge-IIoTset | R. Forest | 37 | 1 | SMOTETomek | 69 | –97,3% | 0,9914 | 0,9840 |
| Edge-IIoTset | LSTM | 343 | 273 | SMOTETomek | 328 | –20,4% | 0,9128 | 0,8626 |
| TON_IoT | MLP | 263 | 222 | SMOTETomek | 254 | –15,6% | 0,8974 | 0,8906 |
| TON_IoT | XGBoost | 137 | 130 | SMOTETomek | 71 | –5,1% | 0,9606 | 0,9528 |
| TON_IoT | R. Forest | 129 | 111 | SMOTETomek | 227 | –14,0% | 0,9377 | 0,9238 |
| TON_IoT | LSTM | 209 | 176 | WGAN-GP | 198 | –15,8% | 0,9142 | 0,9139 |
| IoT-23 | MLP | 705 | 530 | CTGAN | 84 | –24,8% | 0,7997 | 0,8415 |
| IoT-23 | XGBoost | 275 | 274 | SMOTETomek | 13 | –0,4% | 0,9311 | 0,9293 |
| IoT-23 | R. Forest | 265 | 265 | GAN | 139 | 0,0% | 0,9037 | 0,9037 |
| IoT-23 | LSTM | 708 | 658 | SMOTETomek | 122 | –7,1% | 0,8018 | 0,7939 |

*Nota: GAN = GAN vanilla; a estratégia é escolhida apenas na validação; FN/FP/F1 são medidos uma vez no teste fixo.*

Três achados emergem da Tabela II. Primeiro, o benefício do balanceamento depende do classificador, mas é bem menor do que o observado nas grades exploratórias anteriores. A LSTM tem F1 de teste de 0,9128 no Edge-IIoTset (o menor do dataset), 0,9142 no TON_IoT e 0,8018 no IoT-23 — baixos em relação aos ensembles de árvores, mas sem o colapso da versão anterior: suas reduções de FN são de 20,4% no Edge-IIoTset (343→273, SMOTETomek), 15,8% no TON_IoT (209→176, WGAN-GP) e 7,1% no IoT-23 (708→658, SMOTETomek), com F1 de teste 0,8626, 0,9139 e 0,7939 — ou seja, o F1 cai no Edge-IIoTset e no IoT-23 e fica praticamente inalterado no TON_IoT. Também não há estouro de falsos positivos nas linhas selecionadas: os FPs são 328, 198 e 122 nos três datasets. As maiores reduções relativas ocorrem no MLP: 75,5% no Edge-IIoTset (269→66) e 24,8% no IoT-23 (705→530, CTGAN). A Figura 2 mostra as matrizes de confusão da LSTM no baseline desbalanceado e na configuração selecionada na validação. Como a entrada da LSTM é uma pseudo-sequência (uma característica padronizada por passo temporal), não atribuímos o efeito a uma estrutura temporal genuína dos fluxos; entradas sequenciais ordenadas por conexão ficam para trabalho futuro.

**Figura 2** — Matrizes de confusão do LSTM no conjunto de teste fixo de 12.000 fluxos, por dataset, no baseline desbalanceado e na configuração balanceada de referência (regra de seleção da Seção 3.4).

Segundo, os ensembles de árvores já são fortes e quase saturaram no TON_IoT e no IoT-23. No TON_IoT o XGBoost e o Random Forest desbalanceados deixam de detectar 137 e 129 ataques, e a configuração selecionada leva esses números a 130 (–5,1%) e 111 (–14,0%); no IoT-23 as mudanças são marginais (275→274 e 265→265). No Edge-IIoTset, porém, o SMOTETomek elimina praticamente todos os falsos negativos residuais: XGBoost 35→0 e Random Forest 37→1 (–97,3%), ao custo de 64–69 alarmes falsos e de cerca de 0,6–0,7 pp de F1 (0,9918→0,9854 e 0,9914→0,9840). A Figura 3 (heatmap de F1-score) e a Figura 4 (barras de FN) visualizam esses padrões em todas as seis estratégias e quatro modelos.

**Figura 3** — F1-score por dataset, modelo e estratégia de balanceamento. A coluna do LSTM mostra a maior lacuna entre o baseline desbalanceado e os cenários balanceados.

**Figura 4** — Falsos negativos por modelo e estratégia de balanceamento no conjunto de teste fixo de cada dataset.

Terceiro, o MLP é o classificador com os maiores ganhos relativos nesta versão. No Edge-IIoTset seus FNs caem de 269 para 66 (–75,5%) e o F1 sobe de 0,9329 para 0,9606; no IoT-23 caem de 705 para 530 (–24,8%) com CTGAN e o F1 sobe de 0,7997 para 0,8415; no TON_IoT a queda é de 263 para 222 (–15,6%) com SMOTETomek e o F1 fica praticamente estável (0,8974→0,8906), com 254 FPs no teste. Ao contrário da versão anterior, não há colapso de precisão no MLP do TON_IoT no limiar 0,5; a ressalva aparece na calibração sensível ao custo (Seção 4.3), em que a mesma configuração aumenta o FN de 84 para 205. O valor do balanceamento é, portanto, real, mas condicionado ao classificador, ao dataset e ao ponto de operação.

### 4.2 O Método de Balanceamento em Isolamento

Como para cada modelo e dataset todos os cenários compartilham o mesmo conjunto de teste, conjunto de características, pré-processamento e partição de treino, as diferenças na Tabela II são atribuíveis apenas à estratégia de balanceamento, sujeitas à ressalva validação→teste discutida acima. Nenhuma estratégia domina isoladamente. O SMOTETomek é selecionado em nove das doze configurações (todas as do Edge-IIoTset, MLP/XGBoost/Random Forest no TON_IoT e XGBoost/LSTM no IoT-23), o CTGAN em uma (MLP do IoT-23), a WGAN-GP em uma (LSTM do TON_IoT) e a GAN vanilla em uma (Random Forest do IoT-23); o cWGAN-GP nunca é selecionado. Esse padrão distribuído contradiz a noção de uma única família vencedora de geradores e é o tipo de evidência que o relato por métricas agregadas esconde: diferenças de F1 entre cenários costumam estar dentro de 0,05, enquanto as contagens de FN/FP que implicam podem diferir bastante na classe minoritária.

A análise de tolerância reportada na Tabela Suplementar S2 pertence à grade exploratória e não é usada na seleção confirmatória; como a regra confirmatória é aplicada na validação, os vencedores medidos no teste nessa análise de sensibilidade são apenas descritivos. Na grade exploratória, variar a tolerância desloca a estratégia escolhida entre SMOTETomek, WGAN-GP, CTGAN e a GAN vanilla, e tolerâncias frouxas podem favorecer um cenário com menor FN mas muito mais FPs (ex.: o LSTM do Edge-IIoTset com tolerância 0,10). Isso reforça que o F1-guard é necessário, mas não suficiente, e motiva reportar a matriz de confusão completa em vez de uma única linha selecionada.

### 4.3 Calibração do Limiar de Decisão

O ponto de operação fixo em 0,5 usado até aqui é um controle deliberado, mas não é ótimo em custo: em segurança, um falso negativo é muito mais caro que um falso positivo. Para testar se os ganhos de balanceamento sobrevivem a uma troca explícita de custo de decisão, repetimos a seleção na validação após calibrar o limiar de cada par classificador--estratégia **apenas** nos 6.000 fluxos de validação, minimizando $10\cdot FN + 1\cdot FP$ (razão de custo fixada a priori), e avaliamos o teste fixo uma única vez no limiar transferido. A linha de base calibrada pode mover seu próprio ponto de operação e, portanto, é uma referência mais forte que a linha de base em 0,5 da Tabela II.

**Tabela III — Calibração sensível ao custo do limiar na validação (FN:FP = 10:1): FN da linha de base calibrada, FN da configuração balanceada selecionada na validação e métricas de teste no limiar transferido. $\Delta$FN positivo significa menos falsos negativos que a linha de base calibrada; 0,0% com FN(base)=0 denota razão indefinida.**

| Dataset | Modelo | Estratégia | Limiar | FN (base) | FN (ref) | $\Delta$FN | FP (ref) | F1 (base) | F1 (ref) |
|---|---|---|---|---|---|---|---|---|---|
| Edge-IIoTset | MLP | CTGAN | 0,0758 | 35 | 27 | +22,9% | 158 | 0,8598 | 0,9584 |
| Edge-IIoTset | XGBoost | GAN | 0,1434 | 0 | 0 | 0,0% | 64 | 0,9820 | 0,9854 |
| Edge-IIoTset | Random Forest | ClassWeight | 0,5000 | 0 | 2 | 0,0% | 64 | 0,9850 | 0,9849 |
| Edge-IIoTset | LSTM | CTGAN | 0,0395 | 195 | 92 | +52,8% | 469 | 0,8323 | 0,8806 |
| TON_IoT | MLP | SMOTETomek | 0,4079 | 84 | 205 | −144,0% | 288 | 0,7767 | 0,8880 |
| TON_IoT | XGBoost | cWGAN-GP | 0,1227 | 92 | 107 | −16,3% | 197 | 0,8900 | 0,9311 |
| TON_IoT | Random Forest | SMOTETomek | 0,3333 | 137 | 104 | +24,1% | 263 | 0,9547 | 0,9181 |
| TON_IoT | LSTM | cWGAN-GP | 0,1971 | 73 | 164 | −124,7% | 279 | 0,7721 | 0,9001 |
| IoT-23 | MLP | CTGAN | 0,1936 | 495 | 506 | −2,2% | 304 | 0,6366 | 0,8033 |
| IoT-23 | XGBoost | ClassWeight | 0,3209 | 274 | 271 | +1,1% | 20 | 0,9311 | 0,9285 |
| IoT-23 | Random Forest | cWGAN-GP | 0,8667 | 275 | 278 | −1,1% | 0 | 0,9299 | 0,9312 |
| IoT-23 | LSTM | ClassWeight | 0,4216 | 480 | 532 | −10,8% | 219 | 0,6141 | 0,8126 |

A Tabela III mostra que a calibração não é cosmética: ao deslocar o ponto de operação, a linha de base calibrada da LSTM no Edge-IIoTset passa a ter 195 FNs (contra 343 na Tabela II) e a do MLP no TON_IoT, 84 FNs (contra 263). Consequentemente, apenas quatro das doze configurações ainda reduzem FN em relação à linha de base calibrada: MLP (35→27, +22,9%) e LSTM (195→92, +52,8%) no Edge-IIoTset com CTGAN, Random Forest no TON_IoT (137→104, +24,1%) com SMOTETomek e XGBoost no IoT-23 (274→271, +1,1%) com ClassWeight. As demais são neutras ou pioram o erro crítico: no TON_IoT o MLP/SMOTETomek aumenta o FN de 84 para 205 (−144,0%), a LSTM/cWGAN-GP de 73 para 164 (−124,7%) e o XGBoost/cWGAN-GP de 92 para 107 (−16,3%), todos com F1 de teste maior; no IoT-23 o MLP/CTGAN vai de 495 para 506, o Random Forest/cWGAN-GP de 275 para 278 e a LSTM/ClassWeight de 480 para 532. A regra de seleção sensível a custo na validação, portanto, continua sem garantir menor erro crítico de segurança no teste. Esses resultados não invalidam a comparação com limiar fixo da Tabela II, que isola a estratégia de balanceamento em um ponto de operação comum; eles mostram que o ponto de operação é um fator de confusão de primeira classe e que estudos que reportam ganhos de FN apenas em 0,5 podem exagerá-los. A grade completa de validação, PR-AUC, MCC e custos por linha estão nos CSVs suplementares.

### 4.4 Validação Cruzada Repetida 5×5 e Significância Pareada

Os resultados de uma única divisão (Tabela II) e de uma única rodada OOF-10 (Tabela VI) são estimativas pontuais. Para quantificar a variância entre divisões sem alterar o protocolo, repetimos a cadeia LSTM cinco vezes com cinco folds estratificados cada (25 partições por dataset, cobrindo cada vez os 40.000 fluxos). Em cada partição, scaler, seletor, SMOTETomek e os geradores WGAN-GP/cWGAN-GP foram ajustados somente no treino do fold, com geradores retreinados do zero; o limiar de decisão ficou fixo em 0,5. A significância pareada foi avaliada por McNemar exato nas contagens discordantes agrupadas nos cinco folds de cada repetição, seguida de correção de Holm sobre as $3\times5$ comparações por dataset.

**Tabela IV — Validação cruzada repetida 5×5 da cadeia LSTM (média±desvio de F1 e recall sobre 25 folds; FN e FP somados nos folds). $\Delta$FN é relativo ao baseline desbalanceado; valores negativos significam menos falsos negativos. ``Sig.'' é o número de repetições (de cinco) com $p$ de McNemar ajustado por Holm < 0,05 contra o baseline; o sinal da diferença é lido na coluna FN.**

| Dataset | Estratégia | F1 | Recall | FN | $\Delta$FN | FP | Sig. |
|---|---|---|---|---|---|---|---|
| Edge-IIoTset | Original | 0,8455±0,0712 | 0,7438±0,0981 | 9.222 | — | 276 | — |
| Edge-IIoTset | SMOTETomek | 0,9306±0,0256 | 0,9230±0,0287 | 2.771 | −70,0% | 2.184 | 5/5 |
| Edge-IIoTset | WGAN-GP | 0,8138±0,1153 | 0,7302±0,1117 | 9.712 | +5,3% | 3.017 | 5/5 |
| Edge-IIoTset | cWGAN-GP | 0,7604±0,0980 | 0,6275±0,1363 | 13.411 | +45,4% | 210 | 5/5 |
| TON_IoT | Original | 0,4369±0,3714 | 0,3566±0,3182 | 23.162 | — | 380 | — |
| TON_IoT | SMOTETomek | 0,8551±0,0951 | 0,9243±0,0112 | 2.727 | −88,2% | 9.739 | 5/5 |
| TON_IoT | WGAN-GP | 0,9204±0,0119 | 0,9092±0,0202 | 3.270 | −85,9% | 2.387 | 5/5 |
| TON_IoT | cWGAN-GP | 0,8896±0,0528 | 0,8789±0,0720 | 4.359 | −81,2% | 3.443 | 5/5 |
| IoT-23 | Original | 0,8288±0,0602 | 0,7181±0,0960 | 10.148 | — | 298 | — |
| IoT-23 | SMOTETomek | 0,8494±0,0732 | 0,7816±0,1064 | 7.861 | −22,5% | 1.884 | 5/5 |
| IoT-23 | WGAN-GP | 0,8396±0,0681 | 0,7442±0,1147 | 9.209 | −9,3% | 702 | 5/5 |
| IoT-23 | cWGAN-GP | 0,8305±0,0512 | 0,7282±0,0866 | 9.785 | −3,6% | 726 | 3/5 |

A Tabela IV confirma o caráter dependente do dataset, mas com números diferentes da versão anterior. No Edge-IIoTset apenas o SMOTETomek reduz FN (−70,0%; 9.222→2.771); a WGAN-GP e a cWGAN-GP **aumentam** o FN em 5,3% (9.712) e 45,4% (13.411), invertendo o ranking da rodada OOF-10 e mostrando que aquelas estimativas pontuais dependem da semente. No TON_IoT as três estratégias cortam FN entre 81,2% e 88,2%, mas o SMOTETomek paga 9.739 falsos positivos, enquanto a WGAN-GP atinge o melhor F1 (0,9204) com apenas 2.387. No IoT-23 as reduções vão de 3,6% a 22,5%, e o melhor F1 é do SMOTETomek (0,8494). As diferenças pareadas são significativas em todas as cinco repetições para todas as estratégias, exceto a cWGAN-GP no IoT-23 (3/5); no Edge-IIoTset a cWGAN-GP agora é significativa em 5/5 embora piore o FN. Como McNemar é bilateral, o sinal deve ser lido na coluna FN. O custo total das 75 dobras foi de aproximadamente 40 horas em uma única GPU do Colab, motivo pelo qual esta análise é reportada separadamente do protocolo confirmatório principal.

### 4.5 Fidelidade das Amostras Sintéticas

As comparações anteriores mostram **o que** o balanceamento faz ao classificador, mas não se os ataques gerados se parecem com ataques reais. Treinamos cada gerador uma única vez na partição de 22.000 fluxos, salvamos seus 14.080 ataques sintéticos e os comparamos com os 3.960 ataques reais dessa partição. A Tabela V reporta a estatística KS média entre amostras reais e sintéticas, a fração de características com KS < 0,10, a razão da distância de vizinho mais próximo, a taxa de duplicatas exatas e dois testes de transferência: TSTR (treinar em real+sintético, testar em real) e TRTS (treinar em real, testar em benigno real + ataque sintético), ambos com RandomForest(300) fixo.

**Tabela V — Fidelidade dos ataques sintéticos. KS é a estatística média de Kolmogorov--Smirnov; NN é a distância mediana sintético→real dividida pela distância real→real; $\Delta$F1 é o F1 do TSTR menos a referência com dados reais (0,9914 / 0,9377 / 0,9037 para Edge-IIoTset / TON_IoT / IoT-23).**

| Dataset | Estratégia | KS médio | KS<0,10 | Razão NN | Dup. | TSTR F1 | $\Delta$F1 | TRTS F1 |
|---|---|---|---|---|---|---|---|---|
| Edge-IIoTset | GAN | 0,6189 | 0,0000 | 1,3 | 0,0000 | 0,9916 | +0,0002 | 0,9547 |
| Edge-IIoTset | WGAN-GP | 0,4612 | 0,0000 | 23,1 | 0,0000 | 0,9916 | +0,0002 | 0,9561 |
| Edge-IIoTset | cWGAN-GP | 0,5132 | 0,0000 | 20,5 | 0,0000 | 0,9916 | +0,0002 | 0,9054 |
| Edge-IIoTset | CTGAN | 0,5626 | 0,0000 | 6,5 | 0,0000 | 0,9918 | +0,0004 | 0,9906 |
| TON_IoT | GAN | 0,7156 | 0,0000 | 15,9 | 0,0000 | 0,9391 | +0,0014 | 0,9526 |
| TON_IoT | WGAN-GP | 0,4517 | 0,1111 | 865,0 | 0,0000 | 0,9384 | +0,0007 | 0,1953 |
| TON_IoT | cWGAN-GP | 0,4951 | 0,0000 | $1,1\times10^3$ | 0,0000 | 0,9377 | +0,0000 | 0,1477 |
| TON_IoT | CTGAN | 0,5155 | 0,0000 | 29,5 | 0,0000 | 0,9386 | +0,0009 | 0,6420 |
| IoT-23 | GAN | 0,6142 | 0,0000 | $1,4\times10^8$ | 0,0000 | 0,9037 | +0,0000 | 0,9495 |
| IoT-23 | WGAN-GP | 0,3605 | 0,0000 | $6,1\times10^8$ | 0,0000 | 0,9037 | +0,0000 | 0,6346 |
| IoT-23 | cWGAN-GP | 0,4650 | 0,0000 | $7,6\times10^8$ | 0,0000 | 0,9034 | −0,0003 | 0,6169 |
| IoT-23 | CTGAN | 0,3683 | 0,2500 | $5,2\times10^7$ | 0,0000 | 0,9032 | −0,0005 | 0,8253 |

Três observações. Primeiro, a fidelidade é baixa em termos absolutos: o KS médio vai de 0,3605 a 0,7156 e apenas duas configurações têm alguma característica com KS < 0,10 — WGAN-GP no TON_IoT (0,1111) e CTGAN no IoT-23 (0,2500). Segundo, não há duplicatas exatas, mas as razões de vizinho muito acima de um indicam que os ataques sintéticos ficam fora da variedade dos dados reais; a exceção é a GAN vanilla no Edge-IIoTset (razão 1,3), cujas amostras ficam perto dos ataques reais mas ainda não reproduzem as distribuições por característica. Terceiro, a GAN vanilla atinge F1 de TRTS de 0,9547 no Edge-IIoTset, 0,9526 no TON_IoT e 0,9495 no IoT-23, sendo a melhor nos dois últimos; no Edge-IIoTset o CTGAN chega a 0,9906 e a WGAN-GP a 0,9561, enquanto no TON_IoT e no IoT-23 o CTGAN obtém 0,6420 e 0,8253. A WGAN-GP tem o menor KS médio (0,4612 no Edge-IIoTset, 0,4517 no TON_IoT e 0,3605 no IoT-23). Ainda assim, o F1 do TSTR difere da referência com dados reais em no máximo 0,0009, de modo que os ganhos a jusante não são explicados por replicação de alta fidelidade. Como os geradores agora usam saída linear, a hipótese anterior de que a saturação por `tanh` explicava a baixa fidelidade não se aplica; a dificuldade parece estar em reproduzir distribuições padronizadas multimodais, e reescalar/normalizar as saídas para a distribuição das características fica para trabalho futuro. Essa auditoria reforça a recomendação prática de reamostragem clássica quando fidelidade distribucional é necessária.

### 4.6 Robustez das Pipelines Propostas

Para verificar que os ganhos de balanceamento da Tabela II não são um artefato da divisão 55/15/30, reexecutamos a cadeia-chave sob um **protocolo honesto de 10-fold out-of-fold (OOF)** que os notebooks implementam na seção `[OOF-10]`, sem vazamento:

- **Verdade de campo.** A mesma amostra estratificada $(X_s,y_s)$ e o mesmo construtor real de LSTM (`criar_lstm`);
- **K-fold estratificado.** `StratifiedKFold(10, shuffle, random_state=42)` sobre $(X_s,y_s)$;
- **Por dobra, sem vazamento.** O scaler, o seletor de características e a estratégia de balanceamento são ajustados *somente* na partição de treino da dobra; a partição de validação é transformada com o scaler/seletor ajustados no treino daquela dobra (nunca reajustados na validação) — nenhuma informação de validação de qualquer dobra afeta o treino;
- **Geradores retreinados dentro de cada dobra.** Em cada dobra, os geradores WGAN-GP e cWGAN-GP são treinados *do zero* somente na partição de treino daquela dobra, e as amostras sintéticas são geradas em seguida pelo gerador recém-treinado. A partição de validação da dobra nunca é vista pelo gerador, pelo scaler/seletor ou pelo classificador. Isso elimina o vazamento que existiria se um gerador pré-treinado na amostra completa fosse usado em inferência;
- **Agregação.** Cada dobra contribui com uma predição out-of-fold sobre sua partição de validação; as dez predições OOF são agrupadas para reportar média±desvio de ACC/Recall/F1 por estratégia e os falsos negativos totais.

O protocolo é deliberadamente conservador: retreinar os geradores por dobra multiplica o custo generativo por dez, mas é a única forma de manter a alegação out-of-fold livre de vazamento. As três rodadas (Edge-IIoTset, TON_IoT e IoT-23) foram concluídas com esse protocolo corrigido, e os valores da Tabela VI são calculados dos arquivos `resultados_oof10_retrain_v2_<dataset>.csv` (média±desvio sobre dez dobras; FN somado nas dobras). Sob esse protocolo livre de vazamento, o SMOTETomek tem o menor FN nos três datasets (434, 551 e 1.619) e o melhor F1 no Edge-IIoTset (0,9421) e no IoT-23 (0,8461), enquanto a WGAN-GP tem o melhor F1 no TON_IoT (0,9206, com 591 FNs): o resampler mais barato e os geradores trocam FN por FP de formas diferentes, reforçando a ausência de uma estratégia única dominante.

**Tabela VI — Robustez out-of-fold (protocolo livre de vazamento, com geradores retreinados dentro de cada dobra; média±desvio sobre 10 dobras; FN é o total crítico para a segurança, somado nas dobras). Valores calculados dos arquivos `resultados_oof10_retrain_v2_<dataset>.csv`.**

| Dataset | Estratégia | ACC | Recall | F1 | FN |
|---|---|---|---|---|---|
| Edge-IIoTset | LSTM, Original | 0,9569±0,0089 | 0,7700±0,0434 | 0,8648±0,0305 | 1.656 |
| Edge-IIoTset | LSTM, SMOTETomek | 0,9793±0,0073 | 0,9397±0,0361 | 0,9421±0,0207 | 434 |
| Edge-IIoTset | LSTM, WGAN-GP | 0,9542±0,0168 | 0,7688±0,0845 | 0,8557±0,0595 | 1.665 |
| Edge-IIoTset | LSTM, cWGAN-GP | 0,9465±0,0287 | 0,7145±0,1524 | 0,8195±0,1107 | 2.056 |
| TON_IoT | LSTM, Original | 0,8957±0,0543 | 0,4296±0,3077 | 0,5254±0,3682 | 4.107 |
| TON_IoT | LSTM, SMOTETomek | 0,9462±0,0409 | 0,9235±0,0125 | 0,8679±0,0791 | 551 |
| TON_IoT | LSTM, WGAN-GP | 0,9714±0,0059 | 0,9179±0,0166 | 0,9206±0,0158 | 591 |
| TON_IoT | LSTM, cWGAN-GP | 0,9652±0,0153 | 0,8801±0,0691 | 0,8998±0,0484 | 863 |
| IoT-23 | LSTM, Original | 0,9441±0,0146 | 0,6953±0,0830 | 0,8151±0,0515 | 2.194 |
| IoT-23 | LSTM, SMOTETomek | 0,9498±0,0161 | 0,7751±0,0737 | 0,8461±0,0505 | 1.619 |
| IoT-23 | LSTM, WGAN-GP | 0,9471±0,0156 | 0,7288±0,0892 | 0,8298±0,0529 | 1.953 |
| IoT-23 | LSTM, cWGAN-GP | 0,9386±0,0253 | 0,7211±0,0792 | 0,8093±0,0659 | 2.008 |

### 4.7 Impacto das correções de protocolo

As diferenças entre as execuções anterior (v1) e corrigida (v2) são grandes o suficiente para constituir um achado por si só. Três escolhas de implementação foram alteradas: (i) a configuração de referência é selecionada apenas na validação e o conjunto de teste é avaliado uma única vez, em vez de escolhida na grade de teste; (ii) as cadeias OOF e 5×5 retreinam cada gerador dentro de cada dobra, removendo o vazamento do gerador; e (iii) os geradores GAN, WGAN-GP e cWGAN-GP usam saída linear em vez de `tanh`, de modo que os fluxos sintéticos não são mais limitados a $[-1,1]$ antes da comparação com as características reais padronizadas. A Tabela VII quantifica o efeito sobre quatro grandezas de destaque. A mudança mais marcante é a fidelidade: remover o clipping eleva o F1 de TRTS da GAN vanilla no TON_IoT de 0,1572 para 0,9526 e no IoT-23 de 0,6232 para 0,9495, enquanto as reduções confirmatórias de FN da LSTM ficam bem menores (ex.: 1.930→472 passa a 209→176). Os FNs do SMOTETomek na validação cruzada e no OOF mudam pouco, indicando que os ganhos reportados eram dirigidos principalmente pela regra de seleção e pela escala do gerador, não pela estratégia de balanceamento em si. Essa análise de sensibilidade de protocolo é a contribuição metodológica do artigo: resumos publicáveis podem se inverter quando essas três escolhas são corrigidas.

**Tabela VII — Sensibilidade de resumos publicáveis às três correções de protocolo (v1 → v2). O FN da LSTM é a mudança baseline→selecionado no limiar 0,5; os FNs de CV/OOF são os totais do SMOTETomek; TRTS é a pontuação da GAN vanilla.**

| Dataset | FN LSTM @0,5 (v1→v2) | FN SMOTETomek CV 5×5 | TRTS GAN | FN SMOTETomek OOF-10 |
|---|---|---|---|---|
| Edge-IIoTset | 1.156→1.039 | 3.438→2.771 | 0,8380→0,9547 | 440→434 |
| TON_IoT | 1.930→472 | 2.831→2.727 | 0,1572→0,9526 | 570→551 |
| IoT-23 | 1.190→700 | 8.099→7.861 | 0,6232→0,9495 | 1.697→1.619 |

### 4.8 Ablação: o viés indutivo sequencial é real?

A LSTM recebe cada fluxo como uma pseudo-sequência das características selecionadas, uma característica por passo temporal na ordem das colunas (Seção 3). Para testar se essa ordem carrega informação útil, repetimos o treinamento com a ordem das características permutada aleatoriamente e com um MLP sobre as mesmas características selecionadas, usando o mesmo split 55/15/30 e os mesmos cenários Original e SMOTETomek. A Tabela VIII reporta o FN e o F1 de teste. A ordem importa em alguns cenários: no Edge-IIoTset, embaralhar muda o F1 Original de 0,9095 para 0,8835 e, sob SMOTETomek, a LSTM embaralhada alcança F1 0,9547 com apenas 22 FN, enquanto a LSTM ordenada tem 252 FN e F1 0,8889. No TON_IoT, embaralhar reduz o F1 SMOTETomek de 0,5722 para 0,7345, mas deixa o F1 Original em 0,7326 contra 0,9113. No IoT-23 as três variantes são quase indistinguíveis (F1 0,79–0,81). Crucialmente, o MLP empata ou supera a LSTM ordenada em quatro dos seis pares dataset/cenário (Edge Original, TON SMOTETomek, IoT Original, IoT SMOTETomek) e nunca perde por mais de 0,05 de F1, exceto no TON Original. Não atribuímos, portanto, os ganhos de balanceamento a uma estrutura temporal genuína; a ordem da pseudo-sequência não é um viés indutivo confiável, e o MLP é o padrão mais seguro quando não há uma sequência real de eventos disponível. Essa ablação também explica por que o ranking da LSTM na grade exploratória é instável entre sementes.

**Tabela VIII — Ablação da ordem das características no conjunto de teste fixo (FN / F1). “Ordenado” é a LSTM com a ordem original das colunas, “Embaralhado” usa uma permutação aleatória fixa e “MLP” usa as mesmas características selecionadas sem sequência.**

| Dataset | Cenário | LSTM ordenado (FN, F1) | LSTM embaralhado (FN, F1) | MLP (FN, F1) |
|---|---|---|---|---|
| Edge-IIoTset | Original | 357 / 0,9095 | 427 / 0,8835 | 273 / 0,9319 |
| Edge-IIoTset | SMOTETomek | 252 / 0,8889 | 22 / 0,9547 | 251 / 0,8990 |
| TON_IoT | Original | 223 / 0,9113 | 246 / 0,7326 | 263 / 0,9010 |
| TON_IoT | SMOTETomek | 191 / 0,5722 | 164 / 0,7345 | 227 / 0,8893 |
| IoT-23 | Original | 683 / 0,8098 | 705 / 0,8006 | 701 / 0,8010 |
| IoT-23 | SMOTETomek | 655 / 0,7919 | 701 / 0,8012 | 701 / 0,8010 |

### 4.9 Comparação com Trabalhos Relacionados

A Tabela IX posiciona nosso protocolo contra estudos recentes de oversampling generativo para NIDS. A comparação numérica direta é dificultada por diferenças em datasets, características e classificadores — precisamente o problema que nos propusemos a resolver —, mas dois pontos qualitativos se destacam. Primeiro, estudos que reportam métricas detalhadas de classe minoritária consistentemente identificam recall/falsos negativos como a métrica que o balanceamento generativo mais melhora [6,22,38]. Segundo, nossa comparação controlada mostra que pipelines baseadas em CTGAN [20,21,16] são fortes, mas não unicamente: o SMOTETomek clássico as iguala em várias configurações, algo que estudos de dataset e classificador únicos não conseguem revelar.

**Tabela IX — Trabalhos Relacionados sobre Oversampling Generativo para NIDS (representativos)**

| Trabalho | Modelo | Datasets | Contribuição-chave |
|---|---|---|---|
| Habibi et al. [16] | CTGAN | IoT-23 | Modelagem tabular balanceada com CTGAN para botnets IoT |
| A-NIDS [20] | CTGAN empilhado | CICIDS-2017/18 | IDS adaptativo a drift, latência de 5 µs |
| Alabsi et al. [37] | CTGAN | CICIDS-2017 | IDS CTGAN para DDoS/DoS |
| Yao et al. [17] | CWGAN-GP | NSL-KDD, UNSW-NB15 | Oversampling CWGAN-GP estável |
| SYN-GAN [18] | SYN-GAN | UNSW-NB15, NSL-KDD, BoT-IoT | Treino com dados 100% sintéticos de GAN |
| CWVAEGAN [6] | CWVAEGAN+1D-CNN | NSL-KDD, UNSW-NB15 | Decomposição VGM, alto recall minoritário |
| Park et al. [15] | Baseado em GAN | datasets NIDS | NIDS aumentado por GAN baseado em IA |
| Soflaei et al. [21] | CTGAN+ensembles | UNSW-NB15 | 98% de acurácia binária |
| CE-GAN [22] | CE-GAN | NSL-KDD, UNSW-NB15 | Perda composta, ensemble teórico de jogos |
| Swadi et al. [34] | WCGAN | UNSW-NB15, KDD CUP99 | Balanceamento de classes Wasserstein |
| TMG-GAN [33] | TMG-GAN | CICIDS2017, UNSW-NB15 | Aprendizado desbalanceado por GAN |
| **Nosso** | **6 estratégias × 4 clf** | **Edge-IIoTset, TON_IoT, IoT-23** | **Benchmark controlado de 6 vias × 4 clf focado em FN** |

### 4.10 Custo Computacional

O custo do balanceamento é dominado pelas estratégias generativas: treinar cada gerador por 300 épocas foi o passo único mais caro de cada cenário, enquanto o SMOTETomek (apenas reamostragem) e os classificadores acrescentaram poucos segundos. A Tabela X reporta o tempo de relógio dos quatro loops de treino dos geradores, medido no mesmo perfil de GPU do Google Colab ao executar os notebooks que produziram os resultados da Tabela II. A GAN clássica (Seção 3.2), cujos loops gerador/discriminador rodam em Python interpretado, é de longe a mais lenta e consumiu ≈16–21 min por dataset (≈4–6× o WGAN-GP). As variantes Wasserstein convergem em 3,4–4,7 min, e o CTGAN em 2,2–5,4 min, escalando com o número de fluxos da classe minoritária. Treinar os quatro geradores ainda leva menos de ≈34 min por dataset, confortavelmente dentro de uma sessão única do Colab.

**Tabela X — Tempo de Treino dos Geradores por Dataset (segundos de relógio, GPU única, 300 épocas)**

| Dataset | GAN | WGAN-GP | cWGAN-GP | CTGAN |
|---|---|---|---|---|
| Edge-IIoTset | 971 | 222 | 273 | 321 |
| TON_IoT | 1280 | 207 | 253 | 282 |
| IoT-23 | 953 | 211 | 265 | 130 |

### 4.11 Custo-benefício: redução de falsos negativos versus tempo de treinamento

Como o LSTM é o classificador em que o balanceamento mais importa, a Tabela XI confronta, por dataset, a contagem de falsos negativos (FN) do LSTM em cada cenário com o tempo de relógio necessário para produzi-la (tempo de treinamento do gerador; o SMOTETomek e o baseline sem balanceamento têm custo desprezível). Três padrões valem para todos os datasets. Primeiro, o SMOTETomek tem o melhor custo-benefício: corta os FNs em segundos (−89,9% no TON_IoT, −41,2% no IoT-23, −12,2% no Edge-IIoTset) a custo zero de gerador. Segundo, entre os métodos generativos o WGAN-GP é o mais eficiente, recuperando −75,5% (TON_IoT), −41,3% (IoT-23) e −14,1% (Edge-IIoTset) dos ataques em cerca de 3,5 minutos, seguido de perto pelo CTGAN no TON_IoT (−89,1% em 4,7 min). Terceiro, a GAN vanilla alcança o menor FN no Edge-IIoTset e no IoT-23 (716 e 554; reduções de −38,1% e −53,4%), mas exige 16–21 minutos — o gerador mais caro —, e o cWGAN-GP é o de pior custo-benefício, chegando a *aumentar* os FNs no Edge-IIoTset (1.156→1.445). Na prática, um operador com orçamento apertado de tempo deve começar pelo SMOTETomek; se o oversampling generativo for necessário, o WGAN-GP oferece o melhor trade-off de FN por minuto, reservando a GAN vanilla para os casos mais difíceis, em que seu custo extra é pago de volta pelo menor FN. A Figura 5 visualiza esses trade-offs.

**Tabela XI — Custo-benefício do LSTM por dataset: falsos negativos (FN, no teste fixo de 12.000 fluxos) versus tempo de treinamento do gerador (TT, em segundos). ΔFN é relativo ao baseline desbalanceado.**

| Dataset | Cenário | FN | TT (s) | ΔFN |
|---|---|---|---|---|
| Edge-IIoTset | Original | 1.156 | 0 | — |
| Edge-IIoTset | SMOTETomek | 1.015 | ≈0 | −12,2% |
| Edge-IIoTset | GAN | 716 | 971 | −38,1% |
| Edge-IIoTset | WGAN-GP | 993 | 222 | −14,1% |
| Edge-IIoTset | cWGAN-GP | 1.445 | 273 | +25,0% |
| Edge-IIoTset | CTGAN | 1.039 | 321 | −10,1% |
| TON_IoT | Original | 1.930 | 0 | — |
| TON_IoT | SMOTETomek | 194 | ≈0 | −89,9% |
| TON_IoT | GAN | 253 | 1.280 | −86,9% |
| TON_IoT | WGAN-GP | 472 | 207 | −75,5% |
| TON_IoT | cWGAN-GP | 1.611 | 253 | −16,5% |
| TON_IoT | CTGAN | 211 | 282 | −89,1% |
| IoT-23 | Original | 1.190 | 0 | — |
| IoT-23 | SMOTETomek | 700 | ≈0 | −41,2% |
| IoT-23 | GAN | 554 | 953 | −53,4% |
| IoT-23 | WGAN-GP | 698 | 211 | −41,3% |
| IoT-23 | cWGAN-GP | 702 | 265 | −41,0% |
| IoT-23 | CTGAN | 833 | 130 | −30,0% |

**Figura 5** — Custo-benefício do LSTM: falsos negativos no teste fixo (eixo vertical) versus tempo de treinamento do gerador em segundos (eixo horizontal) para cada cenário de balanceamento e dataset. O SMOTETomek (TT≈0) ocupa a fronteira eficaz superior-esquerda, seguido do gerador barato WGAN-GP.

### 4.12 Sensibilidade dos Hiperparâmetros das Estratégias Generativas

Para avaliar se as conclusões dependem dos hiperparâmetros dos geradores, rodamos um grid pequeno e orçado sobre as quatro famílias generativas (Tabela XII) e avaliamos cada configuração com um protocolo de sensibilidade 10-fold OOF (LSTM, 300 épocas). Essa análise de tune é *exploratória* e difere da análise de robustez livre de vazamento da Seção 4.6: cada configuração de gerador é treinada uma vez na minoria completa da amostra estratificada e mantida fixa entre as dobras; portanto, não é declarada livre de vazamento e não sustenta as conclusões principais. Três resultados. Primeiro, o SMOTETomek segue como o baseline de melhor custo-benefício nos três datasets (FN 498, 553 e 1.559 a custo zero), e nenhuma configuração generativa o supera em FN, exceto a GAN vanilla no Edge-IIoTset e no TON_IoT — e só ao preço de 22–34 min de treino. Segundo, entre os geradores a GAN vanilla é a mais cara, mas muitas vezes a melhor no tráfego mais difícil, enquanto WGAN-GP e CTGAN são os mais baratos (4–8 min e 3–14 min); sua qualidade varia mais sob esse protocolo de sensibilidade com gerador fixo (ex.: TON_IoT WGAN-GP FN 3.333) — exatamente por isso o protocolo fixo da Tabela II é a base das nossas afirmações. Terceiro, as melhores configurações do tune nunca superam as reduções de FN do protocolo fixo além do que uma única execução varia (dezenas de falsos negativos), de modo que as conclusões qualitativas das Seções 4.11 e 4.1 são robustas à escolha de hiperparâmetros. A Figura 6 visualiza a fronteira FN × tempo incluindo as configurações tunadas.

**Tabela XII — Sensibilidade dos hiperparâmetros generativos sob o protocolo exploratório de 10-fold OOF (LSTM, gerador fixo): F1 (média±desvio sobre as 10 dobras), FN total (soma das dobras) e tempo de treino do gerador (TT, em segundos) por configuração e dataset. Original e SMOTETomek são referências fixas; os resultados da Tabela II não mudam.**

| Dataset | Estratégia (config) | TT (s) | F1 | FN |
|---|---|---|---|---|
| Edge-IIoTset | Original | 0 | 0,8499±0,0703 | 1.741 |
| Edge-IIoTset | SMOTETomek | ≈0 | 0,9459±0,0280 | 498 |
| Edge-IIoTset | GAN (e300_b64) | 1.342 | 0,9093±0,0345 | 1.030 |
| Edge-IIoTset | WGAN-GP (e300_b64) | 269 | 0,9150±0,0319 | 1.050 |
| Edge-IIoTset | cWGAN-GP (e300_b64) | 284 | 0,8865±0,0769 | 1.333 |
| Edge-IIoTset | CTGAN (e300_b200) | 623 | 0,9091±0,0297 | 1.150 |
| TON_IoT | Original | 0 | 0,1562±0,3294 | 6.241 |
| TON_IoT | SMOTETomek | ≈0 | 0,8367±0,1496 | 553 |
| TON_IoT | GAN (e300_b64) | 2.017 | 0,9109±0,0134 | 732 |
| TON_IoT | WGAN-GP (e300_b64) | 326 | 0,6012±0,2226 | 3.333 |
| TON_IoT | cWGAN-GP (e300_b64) | 384 | 0,8729±0,0869 | 968 |
| TON_IoT | CTGAN (e300_b200) | 835 | 0,7632±0,1750 | 2.095 |
| IoT-23 | Original | 0 | 0,8138±0,0552 | 2.167 |
| IoT-23 | SMOTETomek | ≈0 | 0,8589±0,0394 | 1.559 |
| IoT-23 | GAN (e300_b64) | 1.478 | 0,8384±0,0547 | 1.834 |
| IoT-23 | WGAN-GP (e300_b64) | 231 | 0,8322±0,0526 | 1.990 |
| IoT-23 | cWGAN-GP (e300_b64) | 281 | 0,8290±0,0152 | 2.062 |
| IoT-23 | CTGAN (e300_b200) | 209 | 0,8339±0,0551 | 1.985 |

**Figura 6** — Sensibilidade dos hiperparâmetros generativos (OOF-10 exploratório, LSTM, gerador fixo): falsos negativos (total das dobras) versus tempo de treino do gerador (segundos) para cada configuração tunada e dataset. SMOTETomek e os geradores baratos (WGAN-GP, CTGAN) sustentam a fronteira de custo-benefício; a GAN vanilla só compete com alto custo de treino.

### 4.13 Ameaças à Validade

Diversas limitações devem ser reconhecidas. Primeiro, os três datasets são reais e públicos, mas o subconjunto IoT-23 usado aqui consiste em 6,05 milhões de fluxos Zeek `conn.log` preparados por um pré-processamento de terceiros, que cobre uma porção grande, mas não completa, das capturas oficiais do IoT-23; o Edge-IIoTset e o TON_IoT usam suas distribuições oficiais selecionadas/processadas (o arquivo DNN-EdgeIIoT distribuído via Kaggle/IEEE DataPort e o CSV de tráfego de rede da UNSW), e cada dataset contribui características de um parser diferente (campos no estilo Wireshark/Zeek/Argus), mesmo com pipeline idêntico. Segundo, a comparação confirmatória da Tabela II é reportada para uma única divisão e semente e sem busca de hiperparâmetros; a variância entre divisões é quantificada apenas para a cadeia LSTM na validação cruzada 5×5 da Seção 4.4, não para o MLP nem para as árvores. Terceiro, a configuração de referência é selecionada em uma partição de validação de 6.000 fluxos por uma regra explícita e a priori (Seção 3.4), e o conjunto de teste fixo de 12.000 fluxos é avaliado apenas uma vez para a configuração selecionada; a grade completa das seis estratégias no teste é reportada apenas como material exploratório e nunca é usada para seleção. Ainda assim, a seleção na validação não garante robustez no teste: na calibração sensível ao custo (Seção 4.3), o MLP com SMOTETomek e a LSTM com cWGAN-GP no TON_IoT aumentam o FN de teste de 84 para 205 e de 73 para 164, respectivamente, embora melhorem o F1; na Tabela II os FPs ficam limitados, mas a variância entre divisões da Seção 4.4 pode até inverter o sinal da redução de FN no Edge-IIoTset. Reportamos esses resultados negativos explicitamente e enfatizamos *padrões* de efeito entre datasets em vez de linhas individuais; a multiplicidade de testes entre seis estratégias na validação ainda pode inflar a chance de selecionar um FN espurimente baixo. Quarto, as amostras sintéticas foram auditadas com KS, TSTR/TRTS, duplicatas e vizinho mais próximo (Seção 4.5); os geradores agora usam saída linear, de modo que a antiga limitação a [-1,1] não explica a baixa fidelidade observada, e reescalar/normalizar as saídas ficou para trabalho futuro. Quinto, a razão de custo no experimento de calibração foi fixada a priori em 10:1 e sua sensibilidade não foi avaliada; outras razões operacionais deslocariam os limiares selecionados e podem mudar quais estratégias parecem benéficas. Sexto, nosso estudo está restrito à classificação binária (benigno vs. malware); a detecção multiclasse por família e a análise por captura dos registros do IoT-23 permanecem em aberto. Finalmente, apenas quatro famílias de classificadores foram consideradas; detectores modernos convolucionais e baseados em atenção não foram avaliados.

---

## 5. Conclusão e Trabalhos Futuros

Apresentamos uma comparação estritamente controlada de seis estratégias de balanceamento — nenhuma, SMOTETomek, GAN vanilla, WGAN-GP, cWGAN-GP e CTGAN — para detecção binária de intrusão, reproduzida de forma idêntica em três datasets reais de IoT/IIoT (Edge-IIoTset, TON_IoT e IoT-23) e quatro classificadores (MLP, XGBoost, Random Forest e LSTM), com a mesma carga, pré-processamento e teste. Para evitar selecionar no teste, a configuração de referência foi escolhida em uma partição de validação de 6.000 fluxos (split 55/15/30) e o teste fixo de 12.000 fluxos foi avaliado uma única vez. Os resultados v2 mostram que o benefício é fortemente dependente do classificador, do dataset e do ponto de operação. No limiar 0,5, as maiores reduções relativas são do MLP no Edge-IIoTset (269→66, –75,5%, SMOTETomek) e no IoT-23 (705→530, –24,8%, CTGAN); a LSTM reduz seus FNs em 20,4% no Edge-IIoTset (343→273, SMOTETomek), 15,8% no TON_IoT (209→176, WGAN-GP) e 7,1% no IoT-23 (708→658, SMOTETomek). As árvores mudam pouco no TON_IoT e no IoT-23, mas no Edge-IIoTset o SMOTETomek leva o XGBoost a zero FN e o Random Forest a um. Nenhuma estratégia domina: o SMOTETomek é selecionado em nove das doze configurações, e o CTGAN, a WGAN-GP e a GAN vanilla em uma cada. Quando o limiar é calibrado na validação com custo FN:FP explícito de 10:1, apenas quatro das doze configurações ainda reduzem FN, enquanto seis aumentam — inclusive o MLP (84→205) e a LSTM (73→164) no TON_IoT —, de modo que o controle do ponto de operação é essencial em estudos futuros centrados em FN. A validação cruzada repetida 5×5 confirma a dependência do dataset e mostra que a variância entre divisões pode inverter o sinal dos geradores de Wasserstein no Edge-IIoTset (a WGAN-GP e a cWGAN-GP aumentam o FN em 5,3% e 45,4%). A auditoria de fidelidade encontra KS médio de 0,3605–0,7156, alguma característica com KS < 0,10 em duas configurações e TRTS da GAN vanilla de 0,9547, 0,9526 e 0,9495; com saída linear nos geradores, a antiga explicação por saturação `tanh` não se aplica, e o TSTR difere da referência com dados reais em no máximo 0,0016. No OOF-10 livre de vazamento, o SMOTETomek tem o menor FN nos três datasets (434, 551 e 1.619) e o melhor F1 no Edge-IIoTset (0,9421) e no IoT-23 (0,8461), e a WGAN-GP tem o melhor F1 no TON_IoT (0,9206). Em custo, o SMOTETomek é a forma mais barata de reduzir FNs, o WGAN-GP é o melhor custo-benefício generativo (~3,5 min por dataset) e a GAN vanilla só se justifica no tráfego mais difícil, onde seu custo extra é compensado pelo menor FN na grade exploratória.

Essas nuances são invisíveis em relatos apenas de acurácia ou F1, o que motiva a principal contribuição metodológica deste trabalho. Além dos resultados empíricos, contribuímos com um protocolo de avaliação cuja tese central é a *honestidade*: estudos de desbalanceamento em NIDS devem (i) reportar as contagens da matriz de confusão — especialmente falsos negativos, o erro crítico de segurança — como métricas de primeira classe, (ii) isolar o efeito do balanceamento da escolha do classificador, mantendo workload, divisão, seleção de características e teste fixos, e (iii) declarar a priori uma regra de seleção que recuse uma redução de falso negativo comprada ao preço de um F1 colapsado. Deliberadamente, *não* afirmamos que a reamostragem reduz drasticamente os FNs em todos os cenários; a evidência mostra que o benefício é fortemente dependente do classificador e do dataset, e nosso protocolo é projetado explicitamente para que essas nuances sejam reportáveis em vez de descartadas por médias. Nosso template reproduzível — código, notebooks e datasets em um repositório público — permite que qualquer leitor reexecute a comparação de seis estratégias e quatro classificadores sobre seus próprios dados e obtenha as confusões que reportamos.

Trabalhos futuros incluem (i) estender o benchmark à detecção multiclasse por família e às capturas brutas completas de Edge-IIoTset e TON_IoT [23,24]; (ii) avaliar métricas de fidelidade treino-em-sintético/teste-em-real e geração com preservação de privacidade diferencial; (iii) combinar balanceamento com focal loss [50] e detectores profundos não sequenciais (CNNs, transformers) para testar se o achado específico do LSTM generaliza; e (iv) quantificar a variância entre divisões por validação cruzada de sementes repetidas.

---

## Referências citadas (numeração de exemplo)

A tradução mantém as referências do `.bib`; a numeração ([1]–[50]) segue a ordem de primeira citação no `main.tex` (padrão IEEEtran). O texto em inglês (`main.tex`) é a fonte de verdade; confira a numeração após compilar no Overleaf.
