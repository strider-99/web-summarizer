# Web Summarizer com OpenAI

Este projeto extrai o texto de uma página web e gera um resumo conciso usando a API da OpenAI (GPT-3.5-turbo). Ideal para estudar web scraping, integração com APIs e processamento de linguagem natural.

## Funcionalidades

- Extrai texto de qualquer página web (parágrafos) via BeautifulSoup.
- Limita o tamanho do texto enviado à API usando tokenização precisa com `tiktoken`.
- Gera resumo com modelo de chat da OpenAI (`gpt-3.5-turbo`).
- Configuração flexível via argumentos de linha de comando.
- Segurança: chave da API carregada de variável de ambiente, nunca exposta no código.

## 🧠 Motores de Sumarização

O projeto suporta dois motores:

1. **OpenAI GPT-3.5** – requer chave de API e créditos disponíveis.
2. **Sumy (offline)** – usa algoritmos extrativos (LSA, LexRank, TextRank) e não precisa de internet/API.

Se a chave `OPENAI_API_KEY` estiver configurada no `.env`, o programa tentará usar a OpenAI. Caso contrário, usará automaticamente o Sumy.

## Tecnologias Utilizadas

- Python 3.8+
- Requests
- BeautifulSoup4
- OpenAI API (>=1.0)
- python-dotenv
- sumy
- numpy

## Dependências do NLTK

O modo offline (Sumy) requer os dados de tokenização do NLTK. Se ocorrer erro de `punkt_tab not found`, execute:

(bash) python -c "import nltk; nltk.download('punkt_tab')"

## Instalação

1. Clone o repositório:

git clone https://github.com/strider-99/web-summarizer.git
cd web-summarizer

2. Rode:

python3 main.py --web https://pt.wikipedia.org/wiki/Python --limit 5