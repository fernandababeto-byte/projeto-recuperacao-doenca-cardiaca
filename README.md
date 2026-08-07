# Projeto de Recuperação — Predição de Doença Cardíaca com Machine Learning

**Instituição:** SCTEC  
**Curso:** Fundamentos de Programação, Dados e Machine Learning [T2]

Projeto acadêmico de classificação binária sobre dados relacionados à saúde. As previsões são análises estatísticas para fins didáticos e não constituem diagnóstico médico, recomendação clínica ou dispositivo médico.

## 1. Visão geral

O projeto estuda a variável-alvo `HeartDisease` e compara K-Nearest Neighbors (KNN) com Árvore de Decisão. A classe positiva é `Yes`, tratada como especialmente relevante na avaliação. Como a base é desbalanceada, accuracy isolada não é suficiente: são avaliadas também balanced accuracy, precision, recall, F1-score, specificity, falsos positivos (FP) e falsos negativos (FN).

O resultado é um protótipo acadêmico de apoio à análise e à triagem hipotética. Ele não diagnostica doença, não estabelece causalidade e não está pronto para uso clínico.

## Resumo executivo para a diretoria

O projeto busca identificar padrões de propensão estatística associados à classe `HeartDisease = Yes`. Após a limpeza, essa classe representa 9,0353% dos 301.717 registros, caracterizando forte desbalanceamento. A comparação final considerou KNN com `K=9` e Árvore de Decisão com `max_depth=7`; o KNN foi selecionado no contexto acadêmico porque apresentou maior recall para `Yes` e menor FNR.

| Indicador | KNN — K=9 | Árvore — max_depth=7 |
|---|---:|---:|
| Accuracy | 0.7080 | 0.7522 |
| Balanced accuracy | 0.7298 | 0.7315 |
| Precision — Yes | 0.2020 | 0.2238 |
| Recall — Yes | 0.7564 | 0.7062 |
| F1 — Yes | 0.3188 | 0.3399 |
| Specificity | 0.7031 | 0.7568 |
| FNR | 0.2436 | 0.2938 |
| TN | 38.597 | 41.540 |
| FP | 16.295 | 13.352 |
| FN | 1.328 | 1.602 |
| TP | 4.124 | 3.850 |

O KNN produziu 274 falsos negativos a menos, redução aproximada de 17,10% em relação à Árvore, mas gerou 2.943 falsos positivos a mais. Assim, ele atende melhor à prioridade acadêmica de reduzir FN; a Árvore permanece como alternativa operacional quando se priorizam menos falsos positivos, maior velocidade, maior especificidade e interpretabilidade. Essa comparação orienta uma decisão didática e não autoriza diagnóstico ou implantação clínica.

## 2. Objetivos

- Compreender os dados por meio de EDA.
- Realizar limpeza justificada e preservadora de informação.
- Construir uma feature derivada.
- Preparar corretamente variáveis numéricas e categóricas.
- Prevenir data leakage.
- Preservar o teste com distribuição natural e balancear somente o treino.
- Comparar KNN e Árvore de Decisão em múltiplas configurações.
- Comparar desempenho de treino e teste para analisar overfitting.
- Interpretar matrizes de confusão, FP e FN.
- Selecionar o modelo final por uma regra previamente definida.

## 3. Dataset

Arquivo utilizado: `data/raw/heart_2020_cleaned.csv`.

- Base original: 319.795 registros e 18 colunas.
- Variável-alvo: `HeartDisease`.
- Mapeamento: `No = 0` e `Yes = 1`.
- Valores ausentes na base original: 0.
- Duplicados exatos: 18.078 registros, aproximadamente 5,653% da base original.
- Após a remoção de duplicados: 301.717 registros.

Distribuição de `HeartDisease` após a limpeza:

| Classe | Registros | Percentual |
|---|---:|---:|
| No | 274.456 | 90,9647% |
| Yes | 27.261 | 9,0353% |

Há forte desbalanceamento entre as classes. A referência já documentada para o arquivo é [heart_2020_cleaned.csv](https://drive.google.com/file/d/1hWWx6LmSOSCc3U-_aqzCrlWKMbosVLWC/view?usp=sharing); não são feitas afirmações adicionais sobre origem ou licença.

## 4. Dicionário de dados

A base original contém 17 preditoras e uma variável-alvo. No fluxo de preparação, foram usadas cinco preditoras numéricas (`BMI`, `PhysicalHealth`, `MentalHealth`, `SleepTime` e `Dias_Saude_Debilitada`) e 13 categóricas.

Foi criada a feature:

```text
Dias_Saude_Debilitada = PhysicalHealth + MentalHealth
```

Ela representa a soma dos dias de comprometimento físico e mental, com intervalo compatível com 0 a 60. As variáveis originais foram mantidas. Essa decisão pode introduzir redundância entre a feature derivada, `PhysicalHealth` e `MentalHealth`, reconhecida como limitação. Após a engenharia de atributos, o dataframe de features possui 19 colunas, com 18 preditoras em `X` e o alvo separado.

O dicionário abaixo reúne as 18 colunas originais e a variável derivada. Os grupos seguem os tipos usados no pipeline; as descrições não acrescentam limiares clínicos ou regras de coleta que não estejam documentados no projeto.

| Variável | Tipo/Grupo | Descrição |
|---|---|---|
| `HeartDisease` | Categórica — alvo | Variável-alvo binária, com classes `No` e `Yes`. No processamento, foi mapeada como `No = 0` e `Yes = 1`; o alvo foi mantido fora de `X`. |
| `BMI` | Numérica — preditora original | Valor numérico de BMI presente na base e preservado sem corte clínico arbitrário. |
| `Smoking` | Categórica — preditora original | Indicador categórico binário de tabagismo registrado na base. |
| `AlcoholDrinking` | Categórica — preditora original | Indicador categórico binário associado ao consumo de álcool conforme o registro da base. |
| `Stroke` | Categórica — preditora original | Indicador categórico binário de ocorrência de AVC registrada na base. |
| `PhysicalHealth` | Numérica — preditora original | Quantidade de dias relatados de comprometimento da saúde física, com faixa válida documentada de 0 a 30. |
| `MentalHealth` | Numérica — preditora original | Quantidade de dias relatados de comprometimento da saúde mental, com faixa válida documentada de 0 a 30. |
| `DiffWalking` | Categórica — preditora original | Indicador categórico binário de dificuldade para caminhar registrada na base. |
| `Sex` | Categórica — preditora original | Categoria de sexo registrada na base. |
| `AgeCategory` | Categórica — preditora original | Faixa etária categorizada. |
| `Race` | Categórica — preditora original | Categoria de raça registrada na base. |
| `Diabetic` | Categórica — preditora original | Situação categórica de diabetes registrada na base. |
| `PhysicalActivity` | Categórica — preditora original | Indicador categórico binário de atividade física registrado na base. |
| `GenHealth` | Categórica — preditora original | Avaliação categórica do estado geral de saúde registrada na base. |
| `SleepTime` | Numérica — preditora original | Medida numérica de tempo de sono; os valores documentados após a limpeza permanecem entre 1 e 24. |
| `Asthma` | Categórica — preditora original | Indicador categórico binário de asma registrado na base. |
| `KidneyDisease` | Categórica — preditora original | Indicador categórico binário de doença renal registrado na base. |
| `SkinCancer` | Categórica — preditora original | Indicador categórico binário de câncer de pele registrado na base. |
| `Dias_Saude_Debilitada` | Numérica — preditora derivada | Soma determinística `PhysicalHealth + MentalHealth`, com faixa teórica de 0 a 60. Não representa necessariamente dias únicos e pode ser redundante em relação às duas componentes originais. |

## 5. Estrutura do projeto

```text
projeto-recuperacao-doenca-cardiaca/
├── data/
│   ├── processed/
│   │   └── .gitkeep
│   └── raw/
│       └── heart_2020_cleaned.csv
├── docs/
│   ├── checklist_avaliacao.md
│   └── plano_fases.md
├── notebooks/
│   └── projeto_recuperacao_doenca_cardiaca.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

- `data/raw/`: dataset local utilizado; o CSV é ignorado pelo Git.
- `data/processed/`: diretório reservado, sem CSV processado criado.
- `docs/`: planejamento e checklist de avaliação.
- `notebooks/`: notebook oficial com as seis fases e outputs preservados.
- `requirements.txt`: dependências do ambiente Python.

## 6. Metodologia

### 6.1 Fase 1 — Análise Exploratória dos Dados

A EDA examinou dimensões, tipos, estatísticas descritivas, distribuições, categorias, correlações, duplicados, ausências, possíveis outliers e a distribuição do alvo. Foram analisadas visualmente variáveis relevantes e associações descritivas. Nenhuma limpeza foi aplicada antes dessa análise inicial, evitando mascarar características da base original.

### 6.2 Fase 2 — Limpeza dos dados

Foram removidos somente os 18.078 duplicados exatos, resultando em 301.717 registros. Não houve imputação, pois não havia nulos. Possíveis outliers foram avaliados e preservados: não foram aplicados clipping, winsorization ou remoção indiscriminada, pois valores extremos podem representar observações reais e sua remoção sem justificativa poderia distorcer a base.

### 6.3 Fase 3 — Engenharia de atributos

Foi criada `Dias_Saude_Debilitada = PhysicalHealth + MentalHealth` para sintetizar dias de comprometimento físico e mental. As componentes originais foram mantidas, e a possível redundância é explicitamente reconhecida.

### 6.4 Fase 4 — Preparação e prevenção de data leakage

O split estratificado usou 80% dos registros para treino, 20% para teste, `test_size=0.20` e `random_state=42`:

| Conjunto | Classe 0 | Classe 1 | Total |
|---|---:|---:|---:|
| Treino antes do balanceamento | 219.564 | 21.809 | 241.373 |
| Teste | 54.892 | 5.452 | 60.344 |
| Treino após RandomUnderSampler | 21.809 | 21.809 | 43.618 |

O `RandomUnderSampler` foi aplicado exclusivamente ao treino. O mesmo subconjunto balanceado foi usado nos dois fluxos para uma comparação coerente. O teste permaneceu com sua prevalência natural.

Para KNN, `StandardScaler` foi ajustado apenas nas cinco variáveis numéricas e `OneHotEncoder(handle_unknown="ignore", drop="if_binary")` nas categóricas. Para a Árvore, as numéricas não receberam escala; as categóricas receberam o mesmo tipo de encoder, com representação CSR `float32`. A transformação resultou em 42 atributos.

#### Prevenção de data leakage

- O split ocorreu antes do balanceamento.
- Scaler e encoder foram ajustados somente no treino.
- O teste recebeu apenas transformação, sem participar de ajustes.
- O balanceamento usou somente o treino.
- Nenhuma informação do teste foi usada para ajustar scaler, encoder ou balanceamento.

### 6.5 Fase 5 — Modelagem

Foram avaliadas as configurações KNN `K=3`, `K=5`, `K=7` e `K=9`, com `weights="uniform"`, distância de Minkowski com `p=2`, `algorithm="brute"`, `n_jobs=-1` e previsões em lotes para controle de memória. A melhor configuração KNN foi `K=9`.

Para Árvore de Decisão foram avaliadas `max_depth=3`, `max_depth=5`, `max_depth=7` e `max_depth=None`. A melhor configuração controlada foi `max_depth=7`. A árvore sem limite apresentou forte overfitting: desempenho quase perfeito no treino e queda relevante no teste.

### 6.6 Fase 6 — Avaliação final

Os finalistas foram avaliados com Classification Reports, matrizes de confusão absolutas e normalizadas, TN, FP, FN, TP, accuracy, balanced accuracy, precision, recall, F1, specificity, FPR, FNR, tempos de predição e análise operacional dos erros. A escolha final foi aplicada por regra dinâmica e reproduzível.

## 7. Métricas de avaliação

### Accuracy

Proporção total de previsões corretas. Em base desbalanceada, pode ocultar desempenho insuficiente na classe minoritária.

### Balanced Accuracy

Média do desempenho entre as classes, dando avaliação mais equilibrada.

### Precision — classe Yes

Entre os casos previstos como positivos, quantos realmente são positivos.

### Recall / Sensibilidade — classe Yes

Entre os positivos reais, quantos o modelo identifica.

### F1-score

Média harmônica entre precision e recall.

### Specificity

Capacidade de reconhecer corretamente a classe negativa.

### False Positive Rate — FPR

Proporção de negativos reais classificados incorretamente como positivos.

### False Negative Rate — FNR

Proporção de positivos reais classificados incorretamente como negativos.

Devido ao forte desbalanceamento, nenhuma decisão foi tomada apenas pela accuracy.

## 8. Resultados dos modelos finalistas

| Métrica | KNN — K=9 | Árvore — max_depth=7 |
|---|---:|---:|
| Accuracy | 0.7080 | 0.7522 |
| Balanced accuracy | 0.7298 | 0.7315 |
| Precision — Yes | 0.2020 | 0.2238 |
| Recall — Yes | 0.7564 | 0.7062 |
| F1 — Yes | 0.3188 | 0.3399 |
| Specificity | 0.7031 | 0.7568 |
| FNR | 0.2436 | 0.2938 |
| Tempo de predição no teste | 5.7728 s | 0.0041 s |

A Árvore tem maior accuracy, balanced accuracy, precision, F1 e specificity, além de ser muito mais rápida. O KNN tem maior recall para `Yes` e menor FNR. Portanto, não existe vencedor universal independente do objetivo.

## 9. Análise das matrizes de confusão

| Modelo | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| KNN — K=9 | 38.597 | 16.295 | 1.328 | 4.124 |
| Árvore — max_depth=7 | 41.540 | 13.352 | 1.602 | 3.850 |

O KNN produziu 274 FN a menos, redução aproximada de 17,10% em relação à Árvore. A Árvore produziu 2.943 FP a menos. Assim, o KNN prioriza sensibilidade; a Árvore privilegia specificity e menor carga de falsos alertas.

Um FN é um registro realmente `Yes` previsto como `No`. Em uma triagem hipotética, isso poderia contribuir para falsa sensação de segurança, sem permitir afirmar efeitos clínicos reais. Um FP é um registro `No` previsto como `Yes`; em contexto real, poderia ampliar alertas, avaliações, encaminhamentos, custos, ansiedade e carga operacional. Essas consequências não foram medidas pelo projeto.

## 10. Modelo final selecionado

**KNN com K=9** foi selecionado pela seguinte regra:

1. maior recall da classe Yes;
2. menor FNR;
3. maior balanced accuracy;
4. maior F1;
5. maior specificity;
6. maior precision;
7. menor tempo de predição.

| Métrica do KNN final | Valor |
|---|---:|
| Recall Yes | 0.7564 |
| FNR | 0.2436 |
| Balanced accuracy | 0.7298 |
| F1 Yes | 0.3188 |
| Specificity | 0.7031 |
| Precision Yes | 0.2020 |
| Accuracy | 0.7080 |
| Tempo de predição | 5.7728 s |
| TP / FN / FP / TN | 4.124 / 1.328 / 16.295 / 38.597 |

O KNN venceu porque a prioridade acadêmica definida foi recall de `Yes` e menor FNR, reduzindo FN. Isso não o torna universalmente superior: sua precision para `Yes` é 0.2020, há 16.295 FP, a specificity é menor que a da Árvore, a predição é muito mais lenta e a interpretabilidade é menor.

### Veredito de negócios

Para o contexto acadêmico adotado, o KNN com `K=9` é recomendado quando se atribui maior custo aos falsos negativos, pois identificou uma proporção maior dos casos positivos reais. Em um cenário hipotético de triagem, um FN poderia representar um caso positivo classificado como negativo, contribuindo para falsa sensação de segurança ou menor encaminhamento para avaliação. Um FP poderia provocar mais alertas, exames, encaminhamentos, ansiedade, custos e carga operacional; essas consequências são possibilidades contextuais e não efeitos medidos pelo projeto.

O KNN reduz FN, mas aumenta FP. A Árvore com `max_depth=7` reduz falsos positivos e apresenta maior especificidade, velocidade e interpretabilidade, sendo a alternativa mais coerente quando esses fatores recebem maior peso. Esta recomendação é restrita ao contexto acadêmico do projeto e não constitui indicação de uso clínico real.

#### Análise econômica do trade-off entre FP e FN

O enunciado não atribui valores monetários reais a falsos positivos ou falsos negativos. Portanto, não seria metodologicamente correto inventar valores em reais ou afirmar uma economia financeira efetivamente observada. Para tornar o trade-off quantitativo sem extrapolar os dados, considere:

- `C_FN`: custo médio associado a um falso negativo;
- `C_FP`: custo médio associado a um falso positivo.

Com as contagens observadas no teste, os custos simplificados de classificação incorreta são:

```text
Custo de erros do KNN = 1.328 × C_FN + 16.295 × C_FP
Custo de erros da Árvore = 1.602 × C_FN + 13.352 × C_FP
```

O KNN apresenta 274 FN a menos, mas 2.943 FP a mais. Ele possui menor custo de erro quando:

```text
1.328 × C_FN + 16.295 × C_FP < 1.602 × C_FN + 13.352 × C_FP
2.943 × C_FP < 274 × C_FN
C_FN / C_FP > 2.943 / 274 ≈ 10,74
```

Assim, se o custo médio de deixar de identificar um positivo real for superior a aproximadamente 10,74 vezes o custo médio de gerar um falso alerta, o KNN apresenta menor custo esperado de erro entre os dois modelos avaliados. Se essa relação for inferior a aproximadamente 10,74, a Árvore pode ser economicamente mais favorável por reduzir 2.943 falsos positivos. Se for aproximadamente igual a 10,74, os custos de classificação incorreta ficam próximos do ponto de equilíbrio segundo esta formulação simplificada.

#### Interpretação operacional e carga de alertas

No cenário hipotético da atividade, um falso negativo é um registro `Yes` classificado como `No`. Isso poderia fazer com que um caso que mereceria avaliação adicional não fosse sinalizado; quando esse erro recebe alto custo relativo, maior recall e menor FNR tornam-se prioritários. Um falso positivo é um registro `No` classificado como `Yes` e poderia aumentar a quantidade de alertas, avaliações adicionais, possíveis encaminhamentos, utilização de recursos, carga operacional, custos administrativos ou assistenciais e preocupação ou ansiedade desnecessária. Esses impactos são possibilidades operacionais, não efeitos efetivamente medidos na base.

| Indicador de carga operacional | KNN — K=9 | Árvore — max_depth=7 |
|---|---:|---:|
| `positive_prediction_rate` | 0.3384 | 0.2851 |
| `alerts_per_true_positive` | 4.9513 | 4.4681 |

O KNN sinaliza uma parcela maior do conjunto, o que contribui para seu maior recall, mas amplia a carga de falsos alertas. A Árvore apresenta menor proporção de registros sinalizados e menor quantidade relativa de alertas por verdadeiro positivo. Não foi atribuído custo monetário por alerta.

#### Veredito executivo

Considerando a premissa adotada neste projeto de que o custo de um falso negativo é prioritário no cenário hipotético de triagem, o KNN com `K=9` permanece como o modelo selecionado. A justificativa quantitativa é seu recall de `Yes` de 0.7564, FNR de 0.2436 e 1.328 FN — 274 falsos negativos a menos que a Árvore.

A análise de ponto de equilíbrio mostra que essa decisão também é economicamente coerente caso o custo médio atribuído a um falso negativo seja superior a aproximadamente 10,74 vezes o custo médio de um falso positivo. Se a organização atribuir menor diferença de custo entre FN e FP, ou possuir capacidade operacional limitada para processar alertas, a Árvore com `max_depth=7` pode ser a alternativa mais adequada, pois gera 2.943 FP a menos, apresenta maior especificidade e possui tempo de predição muito inferior.

A escolha do KNN não elimina suas desvantagens: precision de `Yes` de 0.2020, 16.295 FP, specificity de 0.7031, tempo de predição de 5.7728 s — contra 0.0041 s da Árvore — e menor interpretabilidade. Trata-se de uma decisão fundamentada no custo relativo dos erros, não de superioridade geral.

No cenário empresarial hipotético proposto pela atividade, o KNN com `K=9` é o modelo recomendado para avançar como candidato prioritário a uma etapa de produção e validação, sob a premissa de maior custo dos falsos negativos. Isso não constitui recomendação para implantação clínica real. Uma implantação real exigiria validação externa, temporal e populacional, auditoria de viés, avaliação clínica especializada, definição real dos custos de erro e monitoramento de data drift e concept drift.

## 11. Modelo alternativo

**Árvore de Decisão com max_depth=7** é uma alternativa operacionalmente atraente quando a prioridade for reduzir FP, aumentar specificity, aumentar precision e F1, reduzir drasticamente o tempo de predição, aumentar interpretabilidade ou reduzir carga de alertas.

| Métrica da Árvore | Valor |
|---|---:|
| Accuracy | 0.7522 |
| Balanced accuracy | 0.7315 |
| Precision Yes | 0.2238 |
| Recall Yes | 0.7062 |
| F1 Yes | 0.3399 |
| Specificity | 0.7568 |
| FNR | 0.2938 |
| Tempo de predição | 0.0041 s |

Nenhum dos modelos domina o outro em todos os critérios.

## 12. Análise de overfitting

As métricas de treino e teste foram comparadas. No KNN, o gap diminuiu progressivamente conforme `K` aumentou e `K=9` apresentou o melhor equilíbrio entre as configurações avaliadas. A Árvore com `max_depth=7` manteve boa proximidade entre treino e teste. Já a Árvore sem limite atingiu desempenho quase perfeito no treino e sofreu queda significativa no teste, caracterizando forte overfitting; por isso não foi selecionada.

## 13. Limitações

### Random Under Sampling

O balanceamento foi aplicado apenas ao treino, removendo registros da classe majoritária. Isso pode descartar informação útil; outros métodos devem ser avaliados em trabalhos futuros.

### Desbalanceamento natural

O teste permaneceu desbalanceado, com baixa prevalência de `Yes`. Accuracy e weighted average podem parecer elevadas pela influência da classe `No`.

### Feature engineering

`Dias_Saude_Debilitada` usa `PhysicalHealth` e `MentalHealth`; manter a feature derivada e suas componentes pode introduzir redundância.

### Uso do conjunto de teste

No contexto acadêmico, o teste foi utilizado na comparação final das configurações. Isso limita a força de generalização da estimativa final.

### Validação externa, viés e drift

Não foram realizadas validações em outra base, temporal, populacional ou prospectiva. Antes de qualquer aplicação prática, seria necessária auditoria entre grupos e monitoramento de data drift, concept drift e reavaliações periódicas.

### Causalidade e aplicação clínica

O modelo identifica padrões estatísticos, não relações causais. Não é dispositivo médico e não fornece diagnóstico.

## 14. Reprodutibilidade

- `random_state=42` e split estratificado.
- Preprocessamento e prevenção de leakage descritos neste README e no notebook.
- Notebook com outputs preservados e `requirements.txt` disponível.
- SHA-256 do dataset: `90A1E2E8BDCB4ABA54314A41D35D2AC3BE4763E459DF33951E08E415F527F5A8`.

O hash permite verificar que o CSV local é o mesmo utilizado na execução final. O notebook oficial possui 164 células, 69 células de código, 95 Markdown, 30 imagens, execução sequencial de 1 a 69 e zero erros ou tracebacks gravados.

## 15. Como executar o projeto

Para executar o projeto localmente, clone o repositório público e configure o ambiente conforme abaixo:

```bash
git clone https://github.com/fernandababeto-byte/projeto-recuperacao-doenca-cardiaca.git
cd projeto-recuperacao-doenca-cardiaca
python -m venv .venv
```

Ative o ambiente virtual, instale as dependências e abra o notebook:

```powershell
.\.venv\Scripts\Activate.ps1
```

```bash
python -m pip install -r requirements.txt
jupyter notebook notebooks/projeto_recuperacao_doenca_cardiaca.ipynb
```

Antes da execução, coloque o dataset em `data/raw/heart_2020_cleaned.csv` e verifique seu SHA-256 para confirmar a reprodutibilidade.

## 16. Resultados visuais

O notebook preserva 30 imagens geradas ao longo das seis fases. Elas abrangem EDA, distribuição das classes, distribuições das variáveis, correlações, diagnóstico de possíveis outliers, balanceamento do treino, comparação de modelos, análise de overfitting, matrizes de confusão absolutas e normalizadas, comparação de FP/FN e comparação das métricas dos finalistas.

## 17. Versionamento Git

O desenvolvimento incremental foi organizado nas branches reais:

- `chore/estrutura`
- `fase/eda`
- `fase/data-prep`
- `fase/feature-engineering`
- `fase/preparacao`
- `fase/modelagem`
- `fase/avaliacao-final`
- `fase/documentacao-final`
- `main`

Cada fase concluída foi registrada separadamente e integrada à `main`. O repositório público do projeto está disponível em: https://github.com/fernandababeto-byte/projeto-recuperacao-doenca-cardiaca

## 18. Entregáveis

Link do repositório: https://github.com/fernandababeto-byte/projeto-recuperacao-doenca-cardiaca

Link do vídeo: https://drive.google.com/file/d/1lRxmjctaMpH7cLKqcM8oUq1yZrt6-zmY/view?usp=sharing

O vídeo da apresentação está disponível no link acima.

## 19. Uso responsável

> **Aviso:** este projeto é um protótipo acadêmico e não constitui diagnóstico médico. Seus resultados não devem orientar decisões clínicas sem validação apropriada. Correlação não implica causalidade, e o desempenho observado nesta base não garante desempenho em outras populações.

Não houve validação externa, temporal, populacional ou prospectiva. Qualquer aplicação prática exigiria avaliação clínica independente, auditoria de viés e monitoramento contínuo.
