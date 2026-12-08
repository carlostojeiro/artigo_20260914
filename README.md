# Reduzindo Falsos Negativos na Detecção de Malware IoT

**Reducing False Negatives in IoT Malware Detection: A Comparative Study of Generative
Oversampling on the IoT-23 Dataset** — artigo científico IEEE (IEEEtran, journal), alvo
candidato **IEEE Internet of Things Journal (IoT-J)**.

Reexecuta os experimentos das aulas 1-8 e gera o pacote Overleaf do manuscrito.

**Contribuição metodológica:** a Seção ``Impact of Protocol Corrections'' (`main.tex`,
`subsec:protocolo`, Tabela `tab:protocolo`) quantifica como três escolhas de
implementação — seleção só na validação, retreino dos geradores dentro de cada
fold e saída `linear` (em vez de `tanh`) — invertem conclusões publicadas em
resumos exploratórios: o TRTS da GAN vanilla no TON_IoT sobe de 0,1572 para
0,9526 e a redução de FN da LSTM cai de 75,5% para 15,8%.

## Estrutura

```
artigo_20260914/
|-- main.tex                  # Artigo final (Spring International IEEEtran) — fonte única
|-- references.bib
|-- figures/                  # Figuras PDF (vetoriais) + PNG — geradas por make_figures_v2.py
|-- make_figures_v2.py        # Gera as 4 figuras do artigo
|-- overleaf/                 # .zip pronto para Overleaf (ver zip_overleaf.py)
|-- reproducao/
|   |-- artigo_iot23_main_PT.md          # Tradução integral PT-BR espelhada ao main.tex
|   |-- notebooks/                       # Notebooks de Colab (dataset, validação e consolidação)
|   |-- resultados/                      # TODOS os CSVs de resultados (raw + tabelas finais)
|   `-- docs/                            # LEIA-ME da série de aulas, suplementos, etc.
`-- README.md
```

## Compilar (duas formuladas)

1. `python make_figures_v2.py` (opcional, se regenerar figuras).
2. `python zip_overleaf.py` -> gera `overleaf/artigo_iot23_overleaf.zip` (main.tex + bib + figures +
   suplementos).
3. Envie o zip ao Overleaf (Upload Project), compile **duas vezes** com **BibTeX** no meio
   (PDFLaTeX). Alternativa local: TeX Live + `pdflatex main` -> `bibtex main` -> `pdflatex main` ×2.

## Reprodução dos experimentos (Google Colab, ordem)

1. `aula_edge_iiotset.ipynb` -> `resultados_edge_iiotset.csv` (+ `tempos_treino_edge_iiotset.csv`
   + `resultados_oof10_retrain_edge_iiotset.csv`)
2. `aula_ton_iot.ipynb` -> `resultados_ton_iot.csv` (+ `tempos_treino_ton_iot.csv`
   + `resultados_oof10_retrain_ton_iot.csv`)
3. `aula_iot23_real.ipynb` -> `resultados_iot23_real.csv` (+ `tempos_treino_iot23_real.csv`
   + `resultados_oof10_retrain_iot23_real.csv`)
4. `aula_iot23_consolidacao.ipynb` -> consolida os 3 datasets (grade completa, exploratória)

### Protocolo corrigido de seleção (obrigatório para a tabela confirmatória)

A grade completa acima avalia todas as estratégias no test set e serve apenas como
**material exploratório**. A seleção da configuração reportada no artigo deve ser feita
**sem tocar no test set**:

1. `validacao_protocolo.ipynb` (rodar uma vez para `edge_iiotset`, `ton_iot` e
   `iot23_real`, trocando `NB_DATASET`) -> split estratificado **55/15/30**
   (22.000 treino / 6.000 validação / 12.000 teste); scaler e seletor ajustados só no
   treino; as 6 estratégias são treinadas no treino e avaliadas na **validação**;
   a regra `menor FN com F1 ≥ F1max − 0.05` é aplicada só na validação.
   Saídas: `validacao_<dataset>.csv`, `selecao_<dataset>.csv`,
   `confirmatorio_<dataset>.csv`.
2. `consolidacao_validacao.ipynb` -> junta os três `confirmatorio_*.csv` e gera
   `tabela_confirmatoria.csv` (a tabela que deve ir para o `main.tex`).

### OOF corrigido (geradores re-treinados por fold)

O bloco `[OOF-10]` dos três notebooks `aula_*.ipynb` foi corrigido: em cada fold, o
`StandardScaler`, o `SelectPercentile`, o balanceador e os geradores WGAN-GP/cWGAN-GP são
ajustados/treinados **somente na partição de treino do fold**; a partição de validação do fold
nunca é vista pelo gerador. As saídas são `resultados_oof10_retrain_<dataset>.csv` e
`tempos_oof10_retrain_<dataset>.csv`, já presentes em `reproducao/resultados/` e usadas na
Tabela IV do `main.tex`. Os antigos `resultados_oof10_<dataset>.csv` usavam
geradores pré-treinados em inferência e ficam apenas como histórico; **não** são um OOF livre
de vazamento. Os notebooks `tune_*.ipynb` são um estudo de sensibilidade **exploratório** com
gerador fixado entre folds e também não devem ser descritos como OOF honesto.

O teste de 12.000 fluxos é lido **uma única vez**, apenas na coluna da estratégia
já escolhida na validação. Os `resultados_<dataset>.csv` antigos continuam válidos
como grade exploratória, mas **não devem ser usados para escolher** a configuração.

### Calibração de limiar + `class_weight` (próxima rodada)

`reproducao/notebooks/calibracao_limiar.ipynb` estende o protocolo acima sem
sobrescrever os CSVs confirmatórios originais: salva `predict_proba` de validação
e teste, adiciona o cenário `ClassWeight`, escolhe o limiar **só na validação**
minimizando `10*FN + 1*FP` (configurável em `CUSTO_FN`/`CUSTO_FP`) e reporta PR-AUC,
MCC e custo esperado. Saídas: `probabilidades_val_<dataset>.csv`,
`probabilidades_test_<dataset>.csv`, `validacao_calibracao_<dataset>.csv`,
`selecao_calibracao_<dataset>.csv` e `confirmatorio_calibracao_<dataset>.csv`.
Rode uma vez por dataset alterando `NB_DATASET`. Os três datasets já foram rodados
e os resultados estão incorporados na nova Subseção ``Decision-Threshold Calibration''
(`tab:calib`) do `main.tex` e na Tabela III do espelho PT.

### 5×5 CV repetida + McNemar/Holm (próxima rodada)

`reproducao/notebooks/cv5x5_repetida.ipynb` roda 5 repetições × 5 folds sobre os 40.000
fluxos, com geradores retreinados dentro de cada fold e checkpoint no Drive
(`/content/drive/MyDrive/artigo_cv5x5/<dataset>/`). Não é tuning aninhado de hiperparâmetros:
o protocolo é fixo e a sensibilidade já está nos notebooks `tune_*.ipynb`. Saídas por
dataset: `cv5x5_resultados_<dataset>.csv`, `cv5x5_discordancias_<dataset>.csv`,
`cv5x5_resumo_<dataset>.csv`, `cv5x5_mcnemar_<dataset>.csv` e
`cv5x5_comparacao_<dataset>.csv`. É a rodada mais cara do plano; ajuste `N_REPEATS`
na célula 2 se precisar reduzir o orçamento. Os três datasets já foram rodados e os
resultados estão incorporados na Subseção ``Repeated 5$\times$5 Cross-Validation and
Paired Significance'' (`tab:cv5x5`) do `main.tex` e na Tabela IV do espelho PT.

### Auditoria de fidelidade sintética (próxima rodada)

`reproducao/notebooks/fidelidade_sintetica.ipynb` treina cada gerador uma única vez na
partição de 22k, salva `sintetico_<dataset>_<estrategia>.csv` e calcula KS, TV, duplicatas,
distância de vizinho mais próximo, TSTR e TRTS com RandomForest fixo. Saída consolidada:
`fidelidade_<dataset>.csv`. Rode uma vez por dataset alterando `NB_DATASET`. Os três
datasets já foram rodados e os resultados estão incorporados na Subseção
``Fidelity of the Synthetic Samples'' (`tab:fid`) do `main.tex` e na Tabela V do espelho PT.

### Extensões em preparação (Colab)

- `reproducao/notebooks/confirmatorio_multiseed.ipynb`: repete o protocolo
  confirmatório com sementes 42, 7 e 123 (troque `SEED` na célula 2 e rode as
  células 2–10). Saídas com sufixo `_seed<SEED>`; consolide média±desvio de
  FN/F1 em tabela suplementar.
- `reproducao/notebooks/ablacao_ordem_features.ipynb`: compara LSTM com a ordem
  original das features, LSTM com ordem embaralhada e MLP nas mesmas features,
  nos cenários Original e SMOTETomek. Saída `ablacao_ordem_<dataset>.csv`.
  Rode células 1–6 e a última. **CONCLUÍDO** nos três datasets; resultados na
  Subseção ``Ablation: Is the Sequence Inductive Bias Real?'' (`tab:ablacao`).
- Multi-semente v2: use **`confirmatorio_multiseed_v2.ipynb`** (derivado da
  calibração v2). Célula 1: `SEED` em 42/7/123; célula 2: `NB_DATASET`. Rode
  células 1–10; célula 11 baixa `selecao_calibracao_<ds>_v2seed<S>.csv` e
  `confirmatorio_calibracao_<ds>_v2seed<S>.csv`. Resultados consolidados em
  `reproducao/supplementary/tabela_multiseed_v2.txt` (18 CSVs em
  `reproducao/resultados/`). As sementes mostram **alta variância em TON_IoT e
  IoT-23** (v2 calibrado) e maior estabilidade em Edge-IIoTset.
- O notebook antigo `confirmatorio_multiseed.ipynb` (v1) fica em
  `reproducao/resultados/legacy_multiseed/` como análise legada.

### Rerobada em curso: escala de saída dos geradores (v2)

A auditoria de fidelidade mostrou que os geradores usavam `tanh` sobre features
padronizadas, limitando os sintéticos a $[-1,1]$. **Todos os notebooks foram corrigidos
para saída `linear`** (`activation="linear"` nos geradores), mas os resultados atuais
do artigo ainda são da versão antiga. Ordem de reexecução:

1. **CONCLUÍDO:** `calibracao_limiar.ipynb` nos três datasets. Os CSVs v2 foram
   salvos em `reproducao/resultados/` como `probabilidades_{val,test}_v2_<dataset>.csv`,
   `validacao_calibracao_v2_<dataset>.csv`, `selecao_calibracao_v2_<dataset>.csv` e
   `confirmatorio_calibracao_v2_<dataset>.csv`. Com eles reconstrói-se a Tabela II (limiar 0,5)
   e a Tabela III (calibrado), sem depender de `resultados_<dataset>.csv`;
2. **CONCLUÍDO:** `fidelidade_sintetica.ipynb` nos três datasets. Saídas v2 em
   `reproducao/resultados/` (`fidelidade_v2_<dataset>.csv` e `sintetico_v2_*.csv`).
   O KS caiu (ex.: GAN Edge 0,7626→0,6189; WGAN IoT 0,4526→0,3605) e o TRTS da GAN
   vanilla subiu muito (Edge 0,8380→0,9547; TON 0,1572→0,9526; IoT 0,6232→0,9495);
3. **CONCLUÍDO:** `cv5x5_repetida.ipynb` nos três datasets, com checkpoint em
   `/content/drive/MyDrive/artigo_cv5x5_v2/`. Saídas `cv5x5_*_v2_<dataset>.csv` em
   `reproducao/resultados/`. Exemplos: Edge SMOTETomek FN 3.438→2.771; TON WGAN-GP
   F1 0,9137→0,9204; IoT-23 baseline F1 0,8236→0,8288;
4. **CONCLUÍDO:** bloco `[OOF-10]` dos `aula_*.ipynb` (Tabela VI). Para reproduzir,
   rode só as células 1–6 (a 6ª é o pré-processamento que define `X_s`/`y_s`) e a
   última, de número 19, que contém o `[OOF-10]`; em índices Python são
   `cells[0..5]` e `cells[18]`. As saídas são
   `resultados_oof10_retrain_v2_<dataset>.csv` e
   `tempos_oof10_retrain_v2_<dataset>.csv`, sem sobrescrever a v1. A célula salva
   um checkpoint por fold: se a sessão cair, reexecute a última célula para
   continuar dos folds já concluídos;
5. `tune_*.ipynb` (opcional) — checkpoint em `/content/drive/MyDrive/artigo_tune_v2/`.

As Tabelas II–VI do `main.tex` e do espelho PT já foram atualizadas com os CSVs v2
(calibração, fidelidade, CV 5×5 e OOF-10). O grid exploratório dos `aula_*.ipynb`
(`resultados_<dataset>.csv`) e as figuras 3–6 permanecem na versão antiga **por
definição** — são apresentados no artigo como material exploratório, não como
base para a seleção confirmatória. `validacao_protocolo.ipynb` também pode esperar.

**Opcional — Tune de GAN (estudo de sensibilidade/custo, NÃO altera a Tabela II):**
`tune_edge_iiotset.ipynb`, `tune_ton_iot.ipynb` e `tune_iot23_real.ipynb` reusam o download/
pré-processamento e avaliam cada config com **StratifiedKFold(10) OOF** do LSTM, gerando
`tune_oof10_<dataset>.csv` (F1/Recall/ACC média±desvio + FN total + TT do gerador).
Edite `TUNE_GRID` na célula final para controlar o orçamento (para uma passada rápida, 1 config por família).

Cada notebook baixa automaticamente seus CSVs (Colab -> aba Arquivos). Os CSVs de resultados
vão para `reproducao/resultados/` e os suplementos (tabelas de IC95/sensibilidade/tempos) para
`reproducao/supplementary/`.

As aulas 6-7 foram **reescopadas para datasets IoT/IIoT reais** (decisão registrada na sessão):
`aula_iot23_cicids2017.ipynb` e `aula_iot23_unsw_nb15.ipynb` (UNSW-NB15, CICIDS2017 — datasets de
rede geral, não-IoT) ficam como **legado** e não alimentam mais o manuscrito.

## Datasets

- **Edge-IIoTset** (IEEE Access 2022): testbed IoT/IIoT de 7 camadas, 61 features, 14 ataques.
  Arquivo oficial `DNN-EdgeIIoT-dataset.csv` (2.219.201 x 63) via Kaggle/IEEE DataPort; o
  notebook baixa com o seu `kaggle.json` (Kaggle CLI) ou aceita upload manual do CSV.
- **TON_IoT** (IEEE Access 2020, UNSW Canberra): dataset de rede IoT/IIoT (Zeek/Argus) com
  `label` binário e `type` multiclasse; mirror público no HuggingFace com fallback.
- **IoT-23** (Stratosphere Lab): flow features do `conn.log` via mirror preprocessado.
- Todos reduzidos à mesma carga de **40.000 fluxos, 82% benigno / 18% ataque** (semente 42).
  A grade exploratória usa split 70/30 (28.000/12.000); a tabela confirmatória usa
  split 55/15/30 (22.000 treino / 6.000 validação / 12.000 teste), com seleção na
  validação e o teste avaliado uma única vez.

Transparência e limitações documentadas em `main.tex` §"Threats to Validity" e no LEIA-ME.
