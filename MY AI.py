import os
from huggingface_hub import InferenceClient
from duckduckgo_search import DDGS

# 1. 설정 (토큰과 모델명 확인!)
HF_TOKEN = " "
MODEL_NAME = "Qwen/Qwen2.5-72B-Instruct"

client = InferenceClient(model=MODEL_NAME, token=HF_TOKEN)

def ask_ai(prompt, context=""):
    full_prompt = f"아래 [검색 결과]를 참고하여 질문에 한국어로 상세히 답해 주세요.\n\n[검색 결과]:\n{context}\n\n질문: {prompt}"
    response = ""
    
    print("\n🤖 비서 > ", end="")
    try:
        for message in client.chat_completion(
            messages=[{"role": "user", "content": full_prompt}],
            max_tokens=1000,
            stream=True,
        ):
            token = message.choices[0].delta.content
            # NoneType 에러 방지막
            if token is not None:
                response += token
                print(token, end="", flush=True)
    except Exception as e:
        print(f"\n: {e}")
    
    print("\n")
    return response

def main():
    print("==========================================")
    print("🤖 MY AI v1.0 (made by hong seojun)")
    print("종료하려면 '종료'라고 입력하세요.")
    print("==========================================\n")

    while True:
        user_msg = input("나 > ").strip()
        if user_msg.lower() in ["종료", "exit", "quit"]:
            break
        
        print(f"🔍 '{user_msg}'에 대해 정보를 찾는 중입니다...")
        search_data = ""
        try:
            with DDGS() as ddgs:
                results = [r['body'] for r in ddgs.text(user_msg, max_results=3)]
                search_data = "\n".join(results)
        except:
            search_data = "검색 결과를 가져올 수 없습니다."

        ask_ai(user_msg, search_data)

if __name__ == "__main__":
    main()