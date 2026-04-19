import streamlit as st
from huggingface_hub import InferenceClient
from duckduckgo_search import DDGS

# 1. 설정 (토큰은 배포 후 Streamlit Secrets에 넣는 것을 추천하지만, 일단 비워둡니다)
HF_TOKEN = st.secrets["HF_TOKEN"]
MODEL_NAME = "Qwen/Qwen2.5-72B-Instruct"

client = InferenceClient(model=MODEL_NAME, token=HF_TOKEN)

# 웹 페이지 제목 및 정보
st.set_page_config(page_title="MY AI v1.0", page_icon="🤖")
st.title("🤖 MY AI v1.0")
st.caption("made by hong seojun")

# 검색 및 AI 답변 함수
def get_ai_response(user_msg):
    # 1. 검색 데이터 가져오기
    search_data = ""
    try:
        with DDGS() as ddgs:
            results = [r['body'] for r in ddgs.text(user_msg, max_results=3)]
            search_data = "\n".join(results)
    except:
        search_data = "검색 결과를 가져올 수 없습니다."

    # 2. AI에게 질문하기
    full_prompt = f"아래 [검색 결과]를 참고하여 질문에 한국어로 상세히 답해 주세요.\n\n[검색 결과]:\n{search_data}\n\n질문: {user_msg}"
    
    response = ""
    try:
        for message in client.chat_completion(
            messages=[{"role": "user", "content": full_prompt}],
            max_tokens=1000,
            stream=True,
        ):
            token = message.choices[0].delta.content
            if token is not None:
                response += token
                yield token # 실시간으로 글자가 써지는 효과를 줍니다
    except Exception as e:
        yield f"에러 발생: {e}"

# --- 채팅 인터페이스 시작 ---

# 채팅 기록이 없으면 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []

# 저장된 대화 내용을 화면에 표시
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 사용자 입력창 (st.chat_input은 while문 없이 작동합니다)
if user_input := st.chat_input("메시지를 입력하세요"):
    # 1. 내 메시지 표시 및 저장
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. AI 메시지 생성 및 표시
    with st.chat_message("assistant"):
        # 실시간 답변 효과(stream)를 주면서 답변 출력
        full_response = st.write_stream(get_ai_response(user_input))
    
    # 3. AI 답변 저장
    st.session_state.messages.append({"role": "assistant", "content": full_response})
    main()
