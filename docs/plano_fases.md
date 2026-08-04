# Plano das fases

## Fase 1 — Análise Exploratória de Dados

- Dimensões
- Tipos
- Estatísticas descritivas
- Pelo menos três gráficos
- Distribuição do alvo
- Correlação
- Interpretação analítica

## Fase 2 — Tratamento e Limpeza

- Duplicatas
- Valores nulos
- Justificativa de média ou mediana quando aplicável
- Outliers
- Decisão fundamentada

## Fase 3 — Feature Engineering

- Criação de Dias_Saude_Debilitada = PhysicalHealth + MentalHealth
- Validação de NaN e infinito

## Fase 4 — Preparação Segura

- Encoding
- Separação de X e y
- Split 80/20
- stratify=y
- Balanceamento somente no treino
- Escalonamento somente no KNN
- Prevenção de Data Leakage

## Fase 5 — Modelagem e Overfitting

- KNN com pelo menos K = 3, 5, 7 e 9
- Árvore com max_depth = 3, 5, 7 e None
- Comparação de métricas no treino e no teste
- Análise de overfitting

## Fase 6 — Avaliação e Negócio

- Classification Report
- Matrizes de confusão
- Análise de falsos positivos
- Análise de falsos negativos
- Recomendação final para produção
- Impacto médico, psicológico, financeiro e operacional

