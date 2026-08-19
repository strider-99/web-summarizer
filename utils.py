import argparse
import os
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
import openai
import tiktoken
from dotenv import load_dotenv

# Carrega as variáveis de ambiente do arquivo .env
load_dotenv()

# Obtém a chave da API do ambiente
openai.api_key = os.getenv("OPENAI_API_KEY")

# Modelo a ser usado (pode ser gpt-3.5-turbo, gpt-4, etc.)
MODEL_NAME = "gpt-3.5-turbo"

# Limite de tokens para o prompt (deixe margem para o resumo)
MAX_PROMPT_TOKENS = 3500  # Ajuste conforme o modelo

def extrair_texto(url: str) -> str:
    """
    Faz scraping da página e extrai o texto dos parágrafos.
    Retorna uma string com o texto concatenado.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise SystemExit(f"Erro ao acessar a URL: {e}")

    soup = BeautifulSoup(response.content, "html.parser")

    # Extrai texto de <p> e também de outras tags relevantes (opcional)
    paragrafos = [p.get_text(strip=True) for p in soup.find_all("p")]
    texto = "\n".join(paragrafos)

    if not texto:
        raise SystemExit("Nenhum texto encontrado na página.")

    return texto

def limitar_texto_por_tokens(texto: str, max_tokens: int) -> str:
    """
    Corta o texto para que não ultrapasse max_tokens, usando tokenização real.
    """
    encoding = tiktoken.encoding_for_model(MODEL_NAME)
    tokens = encoding.encode(texto)

    if len(tokens) <= max_tokens:
        return texto

    # Pega apenas os primeiros tokens
    tokens_cortados = tokens[:max_tokens]
    return encoding.decode(tokens_cortados)

def resumir_texto(texto: str, limite_resumo: int) -> str:
    """
    Envia o texto para a API da OpenAI e retorna o resumo.
    """
    prompt = f"Resuma o seguinte texto em até {limite_resumo} tokens:\n\n{texto}"

    try:
        response = openai.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "Você é um assistente que resume textos de forma clara e concisa."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=limite_resumo,
            temperature=0.5,
        )
        summary = response.choices[0].message.content.strip()
        return summary
    except openai.OpenAIError as e:
        raise SystemExit(f"Erro na API da OpenAI: {e}")

def main():
    parser = argparse.ArgumentParser(description="Web Scraping Summarizer com OpenAI")
    parser.add_argument(
        "--web",
        type=str,
        default="https://github.com/xiaowuc2/ChatGPT-Python-Applications",
        help="URL da página a ser resumida (default: exemplo)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Número máximo de tokens para o resumo (default: 100)"
    )
    args = parser.parse_args()

    # Verifica se a chave da API foi carregada
    if not openai.api_key:
        raise SystemExit("OPENAI_API_KEY não encontrada. Configure no arquivo .env.")

    print("Extraindo texto da página...")
    texto = extrair_texto(args.web)

    print(f"Texto original: {len(texto)} caracteres")
    texto_limitado = limitar_texto_por_tokens(texto, MAX_PROMPT_TOKENS)
    print(f"Texto limitado a {MAX_PROMPT_TOKENS} tokens para envio.")

    print("Gerando resumo...")
    resumo = resumir_texto(texto_limitado, args.limit)

    print("\n" + "=" * 50)
    print("Resumo:")
    print("=" * 50)
    print(resumo)

if __name__ == "__main__":
    main()