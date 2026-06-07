# 🚦 Projeto ML – Classificação de Gravidade de Acidentes PRF

> **Disciplina:** Inteligência Artificial · Prof. Ronierison Maciel
> **Equipe:** Italo Magno e Lisandro Vieira
> **Bloco:** B – Classificação/Predição  
> **Sistema-alvo:** PRF – Acidentes em Rodovias Federais  
> **Fonte dos dados:** https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos  
> **Acesso:** 2025-05-01 · Licença: Dados Abertos (CC BY)

---

## 🎯 Objetivo

Treinar um modelo que classifique a **gravidade de um acidente rodoviário** (com vítimas fatais, com vítimas feridas, sem vítimas) com base em características do local, condições da via e período do dia, usando dados públicos da PRF (2023).

---

## 🏗️ Arquitetura

```
PRF (dados abertos)
        │
        ▼
app/datasources/public_api.py   ← coleta e leitura dos dados
        │
        ▼
app/models/classification.py    ← pré-processamento, treino, predição
        │
        ▼
app/routers/classification.py   ← endpoints REST (FastAPI)
        │
        ▼
notebooks/cliente_analitico.ipynb ← cliente que consome a API
```

---

## 🚀 Como Rodar

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Subir a API
uvicorn app.main:app --reload

# 3. Documentação interativa
http://localhost:8000/docs

# 4. Treinar o modelo (baixa dados da PRF e treina)
curl -X POST "http://localhost:8000/classify/train?year=2023"

# 5. Fazer uma predição
curl -X POST "http://localhost:8000/classify/predict" \
  -H "Content-Type: application/json" \
  -d '{"uf":"SP","br":116,"km":234.5,"fase_dia":"Pleno dia","sentido_via":"Crescente","condicao_metereologica":"Ceu claro","tipo_pista":"Dupla","tracado_via":"Reta","uso_solo":"Urbano","pessoas":3,"veiculos":2}'
```

---

## 📊 Endpoints

| Método | Rota                  | Descrição                              |
|--------|-----------------------|----------------------------------------|
| GET    | `/health`             | Status da API                          |
| POST   | `/classify/train`     | Treina o modelo com dados PRF          |
| POST   | `/classify/predict`   | Prediz gravidade de um acidente        |

---

## 📁 Estrutura do Repositório

```
projeto-ml/
├── app/
│   ├── main.py                    # Entry point FastAPI
│   ├── datasources/
│   │   └── public_api.py          # Adapter PRF / IBGE
│   ├── models/
│   │   └── classification.py      # Treino e predição
│   └── routers/
│       └── classification.py      # Rotas REST
├── data/
│   ├── raw/                       # Dados originais (não versionados)
│   └── processed/                 # Dados limpos
├── models_saved/
│   ├── model.joblib               # Modelo treinado
│   ├── scaler.joblib              # Scaler
│   ├── encoders.joblib            # Encoders categóricos
│   └── metrics.json              # Métricas com seed fixado
├── notebooks/
│   └── cliente_analitico.ipynb   # Cliente analítico
├── docs/                         # Relatório e estudo de viabilidade
├── requirements.txt
└── README.md
```

---

## 📏 Métricas

As métricas são salvas automaticamente em `models_saved/metrics.json` após cada treino, com `random_seed = 42` para reprodutibilidade.

---

## ⚖️ Ética e LGPD

- Dados pessoais identificáveis (CPF, nome, CNH) são **removidos antes do treino**.
- O modelo foi avaliado quanto a **disparidades por UF e faixa horária**.
- Limitação: modelo treinado em dados de 2023; retreino necessário para uso em produção.
