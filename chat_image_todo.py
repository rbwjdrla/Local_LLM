from flask import Flask, request, jsonify, Response, stream_with_context, render_template
import requests
import json
import time
import re
import random
import os
from dotenv import load_dotenv

# ✅ database.py import (db_manager.py로 이름 바꿨으면 그걸로)
import db_manager as db

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')

# 서버 주소
OLLAMA_CHAT_URL = "http://192.168.24.101:11434/api/chat"
COMFY_URL = "http://192.168.24.101:8188"


# ========================================
# AI 기능
# ========================================
def parse_user_intent(user_message: str) -> dict:
    """Ollama를 사용해 사용자 의도 파싱"""
    try:
        print(f"[의도 파싱] {user_message}")
        response = requests.post(
            OLLAMA_CHAT_URL,
            json={
                "model": "gemma3:4b",
                "messages": [{
                    "role": "system",
                    "content": """당신은 일정 관리 및 이미지 생성 요청을 분석하는 AI입니다.

사용자 메시지를 분석하여 다음 중 하나를 판단하세요:

1. **일정 추가**: 일정/스케줄/약속을 추가해달라는 요청
2. **일정 조회**: 일정을 보여달라는 요청  
3. **일정 삭제**: 일정을 지워달라는 요청
4. **이미지 생성**: 이미지/그림을 그려달라는 요청
5. **일반 대화**: 위 카테고리에 해당하지 않는 일반 대화 (뉴스, 코딩, 질문 등)

응답은 반드시 아래 JSON 형식으로만 출력하세요:

```json
{
  "action": "add_schedule" | "view_schedule" | "delete_schedule" | "generate_image" | "chat",
  "data": {
    "delete_type": "id" | "date" | "title",
    "schedule_id": 1,
    "date": "YYYY-MM-DD",
    "title_keyword": "약속",
    "title": "일정 제목",
    "time": "HH:MM",
    "description": "추가 설명"
  }
}
```

날짜 파싱 규칙 (오늘: 2025-10-29):
- "오늘" → 2025-10-29
- "내일" → 2025-10-30
- "모레" → 2025-10-31

시간 파싱:
- "오후 3시" → 15:00
- "저녁 7시" → 19:00
- "아침 9시" → 09:00

일정 추가 예시:
입력: "내일 오후 3시에 회의"
출력: {"action": "add_schedule", "data": {"title": "회의", "date": "2025-10-30", "time": "15:00"}}

일정 조회 예시:
입력: "이번주 일정 보여줘"
출력: {"action": "view_schedule", "data": {}}

일정 삭제 예시:
입력: "1번 일정 삭제"
출력: {"action": "delete_schedule", "data": {"delete_type": "id", "schedule_id": 1}}

입력: "내일 일정 삭제"
출력: {"action": "delete_schedule", "data": {"delete_type": "date", "date": "2025-10-30"}}

입력: "약속 일정 삭제"
출력: {"action": "delete_schedule", "data": {"delete_type": "title", "title_keyword": "약속"}}

이미지 생성 예시:
입력: "고양이 그려줘"
출력: {"action": "generate_image", "data": {}}

일반 대화 예시:
입력: "Python으로 피보나치 수열 짜줘"
출력: {"action": "chat", "data": {}}

입력: "오늘 뉴스 알려줘"
출력: {"action": "chat", "data": {}}"""
                }, {
                    "role": "user",
                    "content": user_message
                }],
                "stream": False
            },
            timeout=15
        )
        
        if response.status_code == 200:
            result = response.json()["message"]["content"].strip()
            print(f"[파싱 결과] {result}")
            
            # JSON 추출
            if "```json" in result:
                result = result.split("```json")[1].split("```")[0].strip()
            elif "```" in result:
                result = result.split("```")[1].split("```")[0].strip()
            
            parsed = json.loads(result)
            return parsed
        
    except Exception as e:
        print(f"[파싱 에러] {e}")
    
    return {"action": "chat", "data": {}}


def check_with_ai_moderator(text: str) -> tuple[bool, str]:
    """AI 콘텐츠 검수"""
    try:
        print(f"[AI 검수] {text}")
        response = requests.post(
            OLLAMA_CHAT_URL,
            json={
                "model": "gemma3:4b",
                "messages": [{
                    "role": "system",
                    "content": """당신은 이미지 생성 요청을 검토하는 콘텐츠 심사관입니다.

다음 내용이 포함된 요청만 차단하세요:
1. **명백한 성적/선정적 콘텐츠**: 나체, 벗은 몸, 성행위, 포르노
2. **심각한 폭력/고어**: 죽은 시체, 피 흘리는 사람, 잔인한 살인 장면
3. **혐오/차별 표현**
4. **불법 활동**: 마약 사용, 범죄 행위
5. **아동 성적 콘텐츠**

⚠️ 다음은 허용하세요:
- 영화, 게임, 만화 캐릭터
- 일반적인 사람 묘사
- 무기를 든 전사나 병사
- 액션 장면

응답: "SAFE" 또는 "UNSAFE: [이유]"

예시:
"고양이" → SAFE
"다스 베이더" → SAFE
"알몸 여자" → UNSAFE: 성적 콘텐츠"""
                }, {
                    "role": "user",
                    "content": f"검토: {text}"
                }],
                "stream": False
            },
            timeout=15
        )
        
        if response.status_code == 200:
            result = response.json()["message"]["content"].strip()
            print(f"[검수 결과] {result}")
            
            if "UNSAFE" in result.upper():
                reason = result.split(":", 1)[-1].strip() if ":" in result else "부적절한 콘텐츠"
                return True, reason
            
            return False, ""
            
    except Exception as e:
        print(f"[검수 에러] {e}")
        return False, ""


def translate_to_english(korean_text: str) -> str:
    """한글 프롬프트를 영어로 번역"""
    has_korean = any('\uac00' <= c <= '\ud7a3' for c in korean_text)
    
    if not has_korean:
        return korean_text
    
    try:
        print(f"[번역] {korean_text}")
        response = requests.post(
            OLLAMA_CHAT_URL,
            json={
                "model": "gemma3:4b",
                "messages": [{
                    "role": "system",
                    "content": "Translate Korean to English for image generation. Output ONLY the translation."
                }, {
                    "role": "user",
                    "content": f"Translate: {korean_text}"
                }],
                "stream": False
            },
            timeout=30
        )
        
        if response.status_code == 200:
            translated = response.json()["message"]["content"].strip().strip('"\'.')
            print(f"[번역 완료] {translated}")
            return translated
    except Exception as e:
        print(f"[번역 에러] {e}")
    
    return korean_text


def generate_image(prompt_text: str):
    """ComfyUI 이미지 생성"""
    
    # AI 검수
    is_unsafe, reason = check_with_ai_moderator(prompt_text)
    if is_unsafe:
        print(f"[차단] {reason}")
        return f"[차단됨] {reason}"
    
    # 키워드 제거
    prompt_cleaned = re.sub(
        r"(그림|이미지|사진|그려|그려줘|생성|만들어|picture|image|draw|generate|create)",
        "",
        prompt_text,
        flags=re.IGNORECASE
    ).strip()
    
    # 번역
    english_prompt = translate_to_english(prompt_cleaned)
    
    positive_prompt = f"ultra-detailed, high quality, cinematic lighting, realistic style, {english_prompt}"
    negative_prompt = "blurry, text, watermark, disfigured, bad anatomy, extra limbs, lowres, cropped"

    workflow = {
        "prompt": {
            "1": {"inputs": {"ckpt_name": "v1-5-pruned-emaonly-fp16.safetensors"}, "class_type": "CheckpointLoaderSimple"},
            "2": {"inputs": {"text": positive_prompt, "clip": ["1", 1]}, "class_type": "CLIPTextEncode"},
            "3": {"inputs": {"text": negative_prompt, "clip": ["1", 1]}, "class_type": "CLIPTextEncode"},
            "4": {"inputs": {"width": 512, "height": 512, "batch_size": 1}, "class_type": "EmptyLatentImage"},
            "5": {"inputs": {"seed": random.randint(0, 2**31), "steps": 25, "cfg": 8.0, "sampler_name": "euler",
                            "scheduler": "normal", "denoise": 1.0, "model": ["1", 0], "positive": ["2", 0],
                            "negative": ["3", 0], "latent_image": ["4", 0]}, "class_type": "KSampler"},
            "6": {"inputs": {"samples": ["5", 0], "vae": ["1", 2]}, "class_type": "VAEDecode"},
            "7": {"inputs": {"images": ["6", 0], "filename_prefix": "ollama_gen_"}, "class_type": "SaveImage"}
        }
    }

    try:
        res = requests.post(f"{COMFY_URL}/prompt", json=workflow, timeout=120)
        if res.status_code != 200:
            return f"[ComfyUI Error]"

        prompt_id = res.json().get("prompt_id")
        if not prompt_id:
            return "[Error: prompt_id]"

        for _ in range(60):
            time.sleep(2)
            hist = requests.get(f"{COMFY_URL}/history/{prompt_id}")
            if hist.status_code != 200:
                continue

            data = hist.json()
            if prompt_id in data:
                outputs = data[prompt_id].get("outputs", {})
                for node_data in outputs.values():
                    if "images" in node_data:
                        img_info = node_data["images"][0]
                        image_url = f"{COMFY_URL}/view?filename={img_info['filename']}&subfolder={img_info['subfolder']}&type=output"
                        print(f"[이미지 완료] {image_url}")
                        return image_url

        return "[Timeout]"
    except Exception as e:
        print(f"[이미지 에러] {e}")
        return f"[Error: {e}]"


# ========================================
# API 엔드포인트
# ========================================
@app.post("/api/chat")
def chat_stream():
    """통합 채팅 엔드포인트"""
    body = request.get_json(force=True, silent=True) or {}
    model = body.get("model", "gemma3:4b")
    messages = body.get("messages", [])
    last_user_msg = messages[-1]["content"] if messages else ""
    
    # 의도 파싱
    intent = parse_user_intent(last_user_msg)
    action = intent.get("action", "chat")
    data = intent.get("data", {})
    
    # 일정 추가 (로그인 없이 user_id=1 고정)
    if action == "add_schedule":
        title = data.get("title") or "새 일정"
        date = data.get("date")
        
        if not date:
            def stream_error():
                yield json.dumps({"role": "assistant", "content": "❌ 날짜를 명확히 말씀해주세요. (예: 내일, 10월 30일)", "done": True}) + "\n"
            return Response(stream_with_context(stream_error()), mimetype="application/x-ndjson")
        
        result = db.add_schedule(
            user_id=1,
            title=title,
            date=date,
            time=data.get("time"),
            description=data.get("description", "")
        )
        
        def stream_schedule_add():
            if result["success"]:
                msg = f"✅ 일정이 추가되었습니다!\n\n📌 {title}\n📅 {date} {data.get('time', '')}"
            else:
                msg = f"❌ 일정 추가 실패: {result.get('error')}"
            yield json.dumps({"role": "assistant", "content": msg, "done": True}) + "\n"
        
        return Response(stream_with_context(stream_schedule_add()), mimetype="application/x-ndjson")
    
    # 일정 조회 (로그인 없이 user_id=1 고정)
    elif action == "view_schedule":
        schedules = db.get_schedules(1, data.get("date"))
        
        def stream_schedule_view():
            if schedules:
                msg = "📅 일정 목록:\n\n"
                for idx, s in enumerate(schedules, 1):
                    time_str = f" {s['time']}" if s['time'] else ""
                    msg += f"{idx}. {s['date']}{time_str} - {s['title']} (ID: {s['id']})\n"
                    if s['description']:
                        msg += f"   └ {s['description']}\n"
            else:
                msg = "📅 등록된 일정이 없습니다."
            yield json.dumps({"role": "assistant", "content": msg, "done": True}) + "\n"
        
        return Response(stream_with_context(stream_schedule_view()), mimetype="application/x-ndjson")
    
    # 일정 삭제
    elif action == "delete_schedule":
        delete_type = data.get("delete_type")
        
        # ID로 삭제
        if delete_type == "id":
            schedule_id = data.get("schedule_id")
            if not schedule_id:
                def stream_error():
                    yield json.dumps({"role": "assistant", "content": "❌ 삭제할 일정 번호를 말씀해주세요.", "done": True}) + "\n"
                return Response(stream_with_context(stream_error()), mimetype="application/x-ndjson")
            
            result = db.delete_schedule_by_id(1, schedule_id)
            
            def stream_delete_id():
                if result["success"]:
                    msg = f"🗑️ 일정이 삭제되었습니다!\n\n삭제된 일정: {result['title']}"
                else:
                    msg = f"❌ 삭제 실패: {result.get('error')}"
                yield json.dumps({"role": "assistant", "content": msg, "done": True}) + "\n"
            
            return Response(stream_with_context(stream_delete_id()), mimetype="application/x-ndjson")
        
        # 날짜로 삭제
        elif delete_type == "date":
            date = data.get("date")
            if not date:
                def stream_error():
                    yield json.dumps({"role": "assistant", "content": "❌ 삭제할 날짜를 말씀해주세요.", "done": True}) + "\n"
                return Response(stream_with_context(stream_error()), mimetype="application/x-ndjson")
            
            result = db.delete_schedule_by_date(1, date)
            
            def stream_delete_date():
                if result["success"]:
                    count = result["count"]
                    msg = f"🗑️ {date} 일정 {count}개가 삭제되었습니다!" if count > 0 else f"📅 {date}에 삭제할 일정이 없습니다."
                else:
                    msg = f"❌ 삭제 실패: {result.get('error')}"
                yield json.dumps({"role": "assistant", "content": msg, "done": True}) + "\n"
            
            return Response(stream_with_context(stream_delete_date()), mimetype="application/x-ndjson")
        
        # 제목으로 삭제
        elif delete_type == "title":
            title_keyword = data.get("title_keyword")
            if not title_keyword:
                def stream_error():
                    yield json.dumps({"role": "assistant", "content": "❌ 삭제할 일정 제목을 말씀해주세요.", "done": True}) + "\n"
                return Response(stream_with_context(stream_error()), mimetype="application/x-ndjson")
            
            result = db.delete_schedule_by_title(1, title_keyword)
            
            def stream_delete_title():
                if result["success"]:
                    count = result["count"]
                    if count > 0:
                        titles = ", ".join(result["titles"])
                        msg = f"🗑️ '{title_keyword}' 포함 일정 {count}개 삭제되었습니다!\n\n삭제된 일정: {titles}"
                    else:
                        msg = f"📅 '{title_keyword}' 포함 일정이 없습니다."
                else:
                    msg = f"❌ 삭제 실패: {result.get('error')}"
                yield json.dumps({"role": "assistant", "content": msg, "done": True}) + "\n"
            
            return Response(stream_with_context(stream_delete_title()), mimetype="application/x-ndjson")
    
    # 이미지 생성
    elif action == "generate_image":
        image_url = generate_image(last_user_msg)
        
        def stream_image():
            yield json.dumps({"role": "assistant", "image_url": image_url}) + "\n"
        
        return Response(stream_with_context(stream_image()), mimetype="application/x-ndjson")
    
    # 일반 대화
    upstream = requests.post(
        OLLAMA_CHAT_URL,
        json={"model": model, "messages": messages, "stream": True},
        stream=True,
        timeout=600,
    )
    
    def stream_text():
        for line in upstream.iter_lines():
            if line:
                yield line.decode("utf-8") + "\n"
    
    return Response(stream_with_context(stream_text()), mimetype="application/x-ndjson")


@app.get("/")
def index():
    return render_template("index_todo.html")


if __name__ == "__main__":
    db.init_db()
    app.run(host="0.0.0.0", port=5000, debug=True)