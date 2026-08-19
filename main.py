import argparse
import os

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# Importações condicionais para OpenAI e Sumy
try:
    import openai
    import tiktoken
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.text_rank import TextRankSummarizer

# Carrega variáveis de ambiente
load_dotenv()

# Configuração da OpenAI (se disponível)
if OPENAI_AVAILABLE:
    openai.api_key = os.getenv("OPENAI_API_KEY")
    MODEL_NAME = "gpt-3.5-turbo"
    MAX_PROMPT_TOKENS = 3500

def extrair_texto(url: str) -> str:
    """Faz scraping da página e extrai o texto dos parágrafos."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise SystemExit(f"Erro ao acessar a URL: {e}")

    soup = BeautifulSoup(response.content, "html.parser")
    paragrafos = [p.get_text(strip=True) for p in soup.find_all("p")]
    texto = "\n".join(paragrafos)

    if not texto:
        raise SystemExit("Nenhum texto encontrado na página.")

    return texto

def resumir_com_openai(texto: str, limite: int) -> str:
    """Resume usando a API da OpenAI."""
    if not openai.api_key:
        raise ValueError("OPENAI_API_KEY não configurada.")
    try:
        encoding = tiktoken.encoding_for_model(MODEL_NAME)
        tokens = encoding.encode(texto)
        if len(tokens) > MAX_PROMPT_TOKENS:
            tokens = tokens[:MAX_PROMPT_TOKENS]
            texto = encoding.decode(tokens)

        response = openai.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "Você é um assistente que resume textos."},
                {"role": "user", "content": f"Resuma o seguinte texto em até {limite} tokens:\n\n{texto}"}
            ],
            max_tokens=limite,
            temperature=0.5,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        raise RuntimeError(f"Erro na API da OpenAI: {e}")

def resumir_com_sumy(texto: str, limite: int) -> str:
    """Resume usando a biblioteca sumy (extrativo, offline)."""
    parser = PlaintextParser.from_string(texto, Tokenizer("portuguese"))
    # Você pode trocar o algoritmo: Lsa, LexRank, TextRank, Luhn, Edmundson...
    summarizer = LsaSummarizer()
    summarizer.stop_words = [" ", ".", ",", ";", ":", "!", "?", "(", ")"]
    resumo = summarizer(parser.document, limite)
    frases = [str(sentenca) for sentenca in resumo]
    return "\n".join(frases)

def main():
    parser = argparse.ArgumentParser(description="Web Summarizer (OpenAI ou Sumy)")
    parser.add_argument("--web", type=str, default="https://pt.wikipedia.org/wiki/Python",
                        help="URL da página a ser resumida")
    parser.add_argument("--limit", type=int, default=5,
                        help="Número de frases (modo sumy) ou tokens (modo OpenAI)")
    args = parser.parse_args()

    print("Extraindo texto da página...")
    texto = extrair_texto(args.web)
    print(f"Texto original: {len(texto)} caracteres")

    usar_openai = OPENAI_AVAILABLE and openai.api_key

    if usar_openai:
        print("Usando OpenAI para resumir...")
        try:
            resumo = resumir_com_openai(texto, args.limit)
        except Exception as e:
            print(f"Falha na OpenAI, usando Sumy como fallback: {e}")
            resumo = resumir_com_sumy(texto, args.limit)
    else:
        print("Usando Sumy (modo offline)...")
        resumo = resumir_com_sumy(texto, args.limit)

    print("\n" + "=" * 50)
    print("Resumo:")
    print("=" * 50)
    print(resumo)

if __name__ == "__main__":
    main()