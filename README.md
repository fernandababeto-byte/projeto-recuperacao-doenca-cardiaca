# Projeto de Recuperação — Predição de Doenças Cardíacas

**Instituição:** SCTEC  
**Curso:** Fundamentos de Programação, Dados e Machine Learning [T2]

## Contexto

Desenvolvimento de um pipeline preditivo para identificar se um paciente possui propensão a doenças cardíacas.

## Escopo previsto

- **Variável-alvo:** HeartDisease
- **Classes:** Yes e No
- **Modelos previstos:** KNN e Árvore de Decisão
- **Nova variável obrigatória prevista:** Dias_Saude_Debilitada = PhysicalHealth + MentalHealth

**Status:** Projeto em desenvolvimento.

O desenvolvimento será incremental, com branches e commits semânticos. Resultados, métricas e conclusões serão incluídos somente após as etapas de análise e modelagem correspondentes.

## Estrutura de diretórios

    projeto-recuperacao-doenca-cardiaca/
    ├── data/
    │   ├── raw/                 # Base original (não versionada)
    │   └── processed/           # Dados produzidos (não versionados)
    ├── docs/                    # Planejamento e critérios de avaliação
    ├── images/                  # Visualizações do projeto
    ├── notebooks/               # Notebook de desenvolvimento
    ├── src/                     # Código-fonte reutilizável
    ├── .gitignore
    ├── README.md
    └── requirements.txt

## Base de dados

Link oficial: [heart_2020_cleaned.csv](https://drive.google.com/file/d/1hWWx6LmSOSCc3U-_aqzCrlWKMbosVLWC/view?usp=sharing)

O arquivo local esperado é data/raw/heart_2020_cleaned.csv. A base original deve permanecer inalterada.

