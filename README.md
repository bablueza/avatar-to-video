# avatar-to-video

สร้างวิดีโอให้ตัวละคร 3D (Blender) พูดภาษาไทย ปากขยับเป็นรูปคำ และไหว้เมื่อพูด "สวัสดี"
เรนเดอร์จากโมเดลโดยตรง หน้าตาตัวละครจึงไม่เปลี่ยน

```
ข้อความ + ไฟล์เสียง → จับเวลาเสียง (wav2vec2 ไทย) + แยกเสียงอ่าน (pythainlp)
                    → shape key ARKit → Blender Cycles → ffmpeg → MP4
```

## Workflow

![ขั้นตอนจาก avatar เป็นวิดีโอ](docs/workflow.jpeg)

> หมายเหตุ: ในรูป ช่อง "แยกพยางค์+สระ" ระบุว่ายังเขียนด้วยมือ ปัจจุบันทำอัตโนมัติด้วย pythainlp แล้ว

## สิ่งที่ต้องมี

- Linux, NVIDIA GPU (ทดสอบบน A100, driver 535), `ffmpeg`, [uv](https://docs.astral.sh/uv/)
- ไฟล์โมเดล `.blend` **ไม่ได้รวมใน repo นี้** ต้องมี armature, mesh ชื่อขึ้นต้น `Head_Base1`
  ที่มี shape key แบบ ARKit และ action `a1` (ท่ายืน), `a10` (ท่าไหว้)
- ไฟล์เสียงพูด (mp3/wav) จาก TTS ใดก็ได้

## ใช้งาน

```bash
uv sync
uv run --no-sync python -m avatar_video.make \
  --text "สวัสดีค่ะ" --audio speech.mp3 --out out/hello.mp4 \
  --blend /path/to/model.blend
```

ถ้าไม่ใส่ `--blend` จะใช้ `/opt/data/3D/jibjib_0N.blend` ตาม `--character`
โมเดลภาษาจะดาวน์โหลดลง `models/` ในการรันครั้งแรก

## Claude Code skill

[.claude/skills/avatar-video/SKILL.md](.claude/skills/avatar-video/SKILL.md) เขียนตามเครื่องต้นทาง
ให้แก้ path โปรเจกต์ และ `<SERVER_IP>` ให้ตรงกับเครื่องของคุณ
