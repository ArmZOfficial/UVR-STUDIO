# UTWO UVR Studio — UI Redesign Handoff

> เอกสารนี้เขียนให้ AI (หรือคน) ที่จะลงมือแก้โค้ดต่อ อ่านไฟล์นี้ให้จบก่อนเริ่ม
> **เป้าหมาย:** เปลี่ยนหน้าตาแอป `ui/` ให้เป็น liquid glass ชุดเดียวกับเว็บ UTWO (`E:\CandyCore\UTWO WEBSITE\utwo-web`) และทำ UX ใหม่แบบ **ใช้ง่าย 3 ขั้น** รองรับ **ภาษาไทย (ค่าเริ่มต้น) + อังกฤษ**

- ดีไซน์ต้นฉบับ (Claude Design canvas): https://claude.ai/artifact/Djd4EftwvYtQy2ZdmeQqKd
  - แถวบน = ฉบับอังกฤษแบบละเอียด (ใช้ดู look เท่านั้น)
  - **แถวล่าง "ฉบับภาษาไทย — ใช้ง่าย" = layout ที่ต้องสร้างจริง** (ThMain / ThEmpty / ThProcessing)
- โปรเจกต์: Tauri 2 + vanilla HTML/CSS/JS (`ui/index.html`, `ui/styles.css`, `ui/app.js`) — ไม่มี bundler, ไม่มี framework → **ห้ามเพิ่ม React/Tailwind**

---

## 0. ไฟล์ในแพ็กนี้

| ไฟล์ | ใช้ทำอะไร |
|---|---|
| `HANDOFF.md` | เอกสารนี้ |
| `theme.css` | tokens + วัสดุกระจก + คอนโทรลพื้นฐาน (port 1:1 จาก `utwo-web/app/globals.css`) → copy ไป `ui/theme.css` |
| `strings.json` | ข้อความ UI ไทย/อังกฤษทั้งหมด → copy ไป `ui/strings.json` |
| `utwo-logo.png` | โลโก้ UTWO (PNG ขาว ใช้เป็น mask) → copy ไป `ui/assets/utwo-logo.png` |
| `design-source/*.dc.html` | ซอร์สดีไซน์ ใช้อ่านค่า px / สี / ลำดับ element (ดูหัวข้อ 0.1) |

### 0.1 วิธีอ่านไฟล์ `.dc.html`
เป็นฟอร์แมตของ Claude Design ไม่ใช่ HTML ที่เปิดตรงได้
- markup อยู่ใน `<x-dc>…</x-dc>`, CSS ส่วนกลางอยู่ใน `<helmet><style>`
- `{{name}}` = ค่าที่คำนวณใน `renderVals()` ของ `<script type="text/x-dc">` ด้านล่างไฟล์
- `<sc-for list="{{xs}}" as="x">` = loop, `<sc-if value="{{c}}">` = เงื่อนไข
- `/_blob/739f…` = โลโก้ (ใช้ `./assets/utwo-logo.png` แทน)
- **ใช้เป็น spec เท่านั้น ห้าม copy `<x-dc>`/`sc-for` ลงแอป**

---

## 1. กฎที่ห้ามพัง

1. **ห้ามเปลี่ยน/ลบ id เหล่านี้** (app.js ใช้ `getElementById`) — ย้ายตำแหน่ง/ห่อ div ได้ แต่ id ต้องอยู่:
   `btn-ab btn-browse btn-export-mix btn-open-job-dir btn-open-output btn-play btn-reset-mix btn-separate btn-separate-text btn-stop btn-unload-vram drag-overlay drop-empty drop-loaded dropzone file-meta file-name gpu-label icon-pause icon-play master-slider master-val mix-summary mixer-empty mixer-workspace onnx-label pill-gpu pill-onnx preset-list progress-box progress-fill progress-msg progress-pct progress-stage speed-slider speed-val stem-lanes time-current time-total toast-root`
2. **class สถานะที่ app.js toggle** ต้องมีสไตล์ในธีมใหม่: `hidden active selected pill-ok pill-loading pill-err active-mute active-solo is-original muted-lane solo-lane drag-active toast-ok toast-err`
3. class ที่ app.js สร้างผ่าน innerHTML: `preset-card preset-top preset-name preset-badge preset-desc preset-foot tag-cached stem-lane stem-controls stem-head stem-name stem-reveal stem-buttons btn-ms btn-mute btn-solo stem-gain-slider stem-db stem-wave-wrap stem-canvas toast`
4. ห้ามแตะ `invoke(...)` / `listen(...)` / logic เสียง (Web Audio, export) — งานนี้คือ UI + i18n
5. `worker/worker.py` เพิ่งถูกแก้ (มี 9 presets แล้ว ดูหัวข้อ 5) **อ่านไฟล์ล่าสุดทุกครั้งก่อนแก้** อย่าเชื่อ README

---

## 2. ระบบดีไซน์ (สรุป)

- **โทน:** ขาวดำล้วน พื้น `#0b0b0d` + แสงไหมแบบเว็บ (`.app-shell` ใน theme.css) **ไม่มีเส้น grid / gradient สีจัด / emoji**
- **ตัวอักษร:** `Geist` (ละติน) → `Anuphan` (ไทย) fallback อัตโนมัติ, `Geist Mono` เฉพาะ timecode / ตัวเลข %
- **วัสดุ:**
  - `.glass` = แผ่นใหญ่ไม่กี่ชิ้น (topbar, panel ซ้าย 3 ชิ้น, transport bar, popover, การ์ด progress)
  - `.glite` = ของที่ซ้ำหลายชิ้น (stem lane) ไม่มี backdrop-filter เพื่อให้ลื่น
  - `.lens` = ไอคอนวงกลม/สี่เหลี่ยมมันวาว
- **ปุ่ม:** หลัก = `.btn-primary` แคปซูลขาว (มีได้ทีละ 1 จุดต่อหน้าจอ: "เริ่มแยกเสียง" หรือปุ่ม Play), รอง = `.btn-ghost`
- **รัศมี:** panel 24 · lane 18 · การ์ด 16 · ปุ่ม/pill 999
- **สี stem** (ตรงกับหน้า BPM/Loudness ของเว็บ):
  `Vocals #8bc8f5 · Drums #ff8a80 · Bass #ffd257 · Guitar #f66bb0 · Piano #c084fc · Other #b4b4bb · Instrumental #7ce0a3`
- **สีสถานะ:** ok `#7ce0a3` · warn/busy `#ffd257` · error `#ff8a80` · info `#8bc8f5`
- **ทัชทาร์เก็ต:** ปุ่มทั่วไปสูง ≥ 44px, ปุ่มในเลน (ปิด/เดี่ยว) 32px

---

## 3. ฟอนต์ (แอปต้องใช้ได้ offline)

ห้ามโหลดจาก Google Fonts ตอนรัน ให้ bundle ไว้ใน `ui/fonts/`:
- `Geist-Variable.woff2`, `GeistMono-Variable.woff2` — จาก npm `geist` (`node_modules/geist/dist/fonts/...`) หรือ github.com/vercel/geist-font
- `Anuphan-Variable.woff2` — จาก npm `@fontsource-variable/anuphan` (ไฟล์ thai + latin) หรือ Google Fonts download
- ชื่อไฟล์ต้องตรงกับ `@font-face` ใน `theme.css` (ถ้าได้ไฟล์ชื่ออื่น แก้ path ใน theme.css)
- ทั้งสองฟอนต์เป็น OFL → แจกพร้อมแอปได้ ใส่ไฟล์ license ไว้ใน `ui/fonts/`

---

## 4. Layout ที่ต้องสร้าง (อ้างอิง `ThMain.dc.html`)

หน้าต่าง Tauri: 1340×860 (min 1020×680) — `tauri.conf.json` ไม่ต้องแก้ ยกเว้นเปลี่ยน `backgroundColor` เป็น `#0b0b0d`

```
.app-shell (padding 14 16 16, flex column, gap 14)
├─ header.topbar.glass  (แคปซูล สูง 60, grid 1fr auto 1fr)
│   ├─ ซ้าย: .logo 46×30 + "UVR Studio"
│   ├─ กลาง: #pill-gpu  → ข้อความเดียวแบบคนทั่วไปเข้าใจ (status.gpu.*)
│   └─ ขวา: .seg ภาษา [ไทย|EN] · #btn-open-output (btn-ghost) · ปุ่ม ⋯ (#btn-more, ใหม่)
│        └─ popover .glass.pop (#more-menu, ใหม่): ความเร็ว (#speed-slider,#speed-val) ·
│           #btn-unload-vram "คืนหน่วยความจำการ์ดจอ" · บรรทัดสถานะระบบ (#pill-onnx ย้ายมาไว้ตรงนี้)
└─ main.workspace (flex wrap, gap 14)
    ├─ aside.sidebar (กว้าง 340, ≤1180px → 300) — 3 การ์ด .glass มีหัวข้อ .step เลขวงกลม
    │   ├─ ①  "เลือกเพลง" / "เพลงต้นฉบับ" : #dropzone (#drop-empty, #drop-loaded) + ลิงก์ #btn-browse "เปลี่ยนเพลง"
    │   ├─ ②  "อยากแยกแบบไหน" (flex:1) : 2 การ์ด .choice (mode) → .seg คุณภาพ [ดีที่สุด (แนะนำ) | เร็ว]
    │   │      → บรรทัดเล็ก "ใช้โมเดล X · พร้อมใช้" + ลิงก์ "ดูโมเดลทั้งหมด" (เปิด #preset-list แบบเดิม = โหมดขั้นสูง)
    │   └─ ③  "บันทึกเป็นไฟล์" : .seg WAV/FLAC/MP3 + คำอธิบายฟอร์แมต 1 บรรทัด + #btn-separate (.btn-primary)
    │          + #progress-box (แถบ 8px สีขาวเรือง) + ปุ่ม "ยกเลิก" (ถ้า backend รองรับ; ถ้าไม่รองรับ ซ่อนไว้)
    └─ section.mixer-stage (flex 1)
        ├─ .transport-bar.glass (r24): #btn-play (วงกลมขาว 46) · #btn-stop (ghost 44) · timecode (Geist Mono 15)
        │   · A/B = .seg 2 ปุ่ม [แทร็กที่แยก | เพลงต้นฉบับ] · ขวา: "เสียงรวม" #master-slider + #master-val (%) · #btn-export-mix "บันทึกมิกซ์นี้"
        ├─ meta row: #mix-summary "6 แทร็ก" (+ badge ฟ้า "กำลังฟังเพลงต้นฉบับ" เมื่อ A/B=original) · #btn-reset-mix · #btn-open-job-dir
        ├─ #mixer-empty  → หน้า ThEmpty (hero ตัวโครม + การ์ดวางไฟล์มี .rim-auto + แถบ 3 ขั้น)
        ├─ #processing-card (ใหม่) → การ์ด .glass กลางจอ "64%" ตัวโครม 64px + skeleton lanes .shim (ThProcessing)
        └─ #mixer-workspace → #stem-lanes (.stem-lane.glite สูง 90, ถ้ามี 2 แทร็กสูง 150)
            คอลัมน์ซ้าย 236px: จุดสี + ชื่อไทย + ปุ่ม .tg "ปิด" / "เดี่ยว" ; แถว 2: slider (accent = สี stem) + ค่า %
            คอลัมน์ขวา: canvas waveform
        └─ แถบ hint ล่าง: "คลิกที่คลื่นเสียงเพื่อข้ามไปตรงนั้น" · Space · O · 1–6
```

**Responsive:** ≤1180px sidebar 300px + lane col 200px; ≤1100px ซ่อนแถบ hint ล่าง; transport ใช้ `flex-wrap: wrap`

---

## 5. การเปลี่ยนแปลงใน `app.js` (ทำเท่าที่จำเป็น)

### 5.1 สี + ชื่อ stem
```js
const STEM_COLORS = {
  Vocals: "#8bc8f5", Instrumental: "#7ce0a3", Drums: "#ff8a80", Bass: "#ffd257",
  Guitar: "#f66bb0", Piano: "#c084fc", Other: "#b4b4bb",
};
// ชื่อที่แสดง: t(`stem.${stem.name}`)  (ชื่อไฟล์/ข้อมูลภายในยังเป็นอังกฤษเหมือนเดิม)
```

### 5.2 วาด waveform — แบบต่อเนื่องสไตล์ wavesurfer.js (ไม่ใช่แท่ง)
อ้างอิงหน้าตา: https://wavesurfer.xyz/examples/hover/ (ค่าเริ่มต้นของ wavesurfer คือคลื่นทึบต่อเนื่อง สมมาตรบน-ล่าง ไม่มี bar)
เขียนทับลูปวาดแท่งเดิมใน canvas (ห้ามใช้ wavesurfer.js — เหตุผลใน 5.2.1):
- **peaks:** ใช้ `stem.peaks` เดิม แต่ resample ให้ได้ ~1 จุดต่อ 1 CSS px (หรือ 2 จุดต่อ px บนจอ DPR 2) โดยเอา max ของช่วง
- **รูปทรง:** path เดียว ปิดรูป: เริ่มกลาง → ไล่ขอบบน `mid - amp*h*0.48` ซ้ายไปขวา → ไล่ขอบล่าง `mid + amp*h*0.48` ขวากลับซ้าย → `closePath()` → `fill()`
- **3 ชั้น** (วาด path เดียวกัน 3 ครั้งด้วย `ctx.save(); ctx.beginPath(); ctx.rect(...); ctx.clip();`):
  1. ส่วนที่ยังไม่เล่น: `rgba(255,255,255,0.17)`
  2. ส่วน preview ตั้งแต่หัวอ่านถึงเส้น hover: `rgba(255,255,255,0.36)`
  3. ส่วนที่เล่นแล้ว: สีของ stem + `ctx.shadowColor = color + "66"; ctx.shadowBlur = 6`
- เส้นกลางบางๆ `rgba(255,255,255,0.08)` 1px
- เลนที่ mute / ถูก solo ตัดออก / โหมด A/B=original: วาดชั้นเดียวทั้งเส้นด้วย `rgba(255,255,255,0.10)` ไม่มีสี stem
- padding แนวนอน 16px, แนวตั้ง 10px (ต้องตรงกับค่าที่ใช้คำนวณ hover/seek)
- คลิกตรงไหนในเลน = seek ไปตรงนั้น (ใช้สูตรเดียวกับ hover)
- หัวอ่าน: กว้าง 2px สีขาว + glow (`shadowBlur 10`, `rgba(255,255,255,.7)`)
- redraw ผ่าน `requestAnimationFrame` เท่านั้น และ cache path ของแต่ละเลน (สร้างใหม่เฉพาะตอน resize/เปลี่ยน gain) ตอนเล่นแค่เปลี่ยน clip rect

### 5.2.1 Hover preview (แบบ wavesurfer.js Hover plugin — https://wavesurfer.xyz/examples/hover/)
**ไม่ต้องเพิ่ม wavesurfer.js** — แอปมี Web Audio mixer หลายแทร็กที่ sync กันอยู่แล้ว ถ้าใช้ wavesurfer แต่ละ instance จะมีเสียง/เวลาแยกกันและชนกับ mixer เดิม ให้ทำ overlay เองบน `.stem-wave-wrap`:
- `mousemove` บน `.stem-wave-wrap` ใดก็ได้ → `state.hoverFrac = (clientX - rect.left - padX) / (rect.width - 2*padX)` (clamp 0–1) แล้วขอ redraw ผ่าน `requestAnimationFrame` (อย่าวาดทุก event)
- **เส้น hover** แสดงพร้อมกันทุกเลนที่ x เดียวกัน: กว้าง 1px `rgba(255,255,255,.55)` (หัวอ่านจริง 2px ขาวเรือง — ต้องแยกออกจากกันได้)
- **ป้ายเวลา** แสดงเฉพาะเลนที่เมาส์อยู่: `.glass` r8, padding 3×8, Geist Mono 11px, `top: 6px`, อยู่ขวาของเส้น +6px; ถ้า `hoverFrac > 0.88` ให้ย้ายไปซ้ายของเส้น (เหมือน `labelPreferLeft`) — ทำเป็น DOM element (absolute) ไม่ต้องวาดบน canvas
- **preview ช่วง:** ชั้นที่ 2 ใน 5.2 (`rgba(255,255,255,.36)`) ให้เห็นว่ากดแล้วจะข้ามไปถึงไหน
- `mouseleave` → `hoverFrac = null` ซ่อนทั้งหมด; คลิก = seek ตามเดิม; cursor: pointer
- ข้อความป้ายใช้ฟอร์แมตเดียวกับ timecode (`mm:ss.s`)
- ดูตัวอย่างที่กดเล่นได้ใน `ThMain.dc.html` (โหมด Play แล้วเอาเมาส์ไปชี้บนคลื่นเสียง)

### 5.3 แสดงความดังเป็น % (ง่ายกว่า dB)
`stem-db` และ `master-val` → `Math.round(gain*100) + "%"` (เก็บ dB ไว้ใน `title` ได้สำหรับคนที่ต้องการ)

### 5.4 ปุ่มในเลน
`btn-ms btn-mute` → ข้อความ `t("lane.mute")`, `btn-ms btn-solo` → `t("lane.solo")`, เพิ่ม class `tg` และ `title` จาก strings
ปุ่ม `.stem-reveal` (FILE) → ย้ายเป็นไอคอนโฟลเดอร์เล็ก หรือซ่อน (มี "เปิดโฟลเดอร์แทร็ก" ด้านบนแล้ว)

### 5.5 A/B เป็น segmented 2 ปุ่ม
เปลี่ยน `#btn-ab` ให้เป็นกล่อง `.seg` ที่มี 2 ปุ่ม (`data-ab="stems"`, `data-ab="original"`)
แก้จุดที่ตอนนี้ทำ `el.btnAb.textContent = state.compareOriginal ? "A/B: ORIGINAL" : "A/B: STEMS"` เป็น set `aria-pressed` ของ 2 ปุ่มลูก
click ปุ่มลูก → เรียกฟังก์ชัน toggle เดิมเฉพาะเมื่อค่าที่เลือกต่างจากปัจจุบัน; ปุ่ม `O` ยังทำงานเหมือนเดิม

### 5.6 ขั้น ② แบบง่าย (mode + quality → preset)
ใช้ `id` ใน `CURATED_PRESETS` ของ worker (อย่าใช้ชื่อ/แบดจ์):

| mode | quality | preset id | model_filename |
|---|---|---|---|
| `vocal_inst` | best | `vocal_bs_roformer` | `model_bs_roformer_ep_317_sdr_12.9755.ckpt` |
| `vocal_inst` | fast | `vocal_fast_onnx` | `Kim_Vocal_2.onnx` |
| `stems` | best | `stems_6_bs_roformer_sw` | `BS-Roformer-SW.ckpt` |
| `stems` | fast | `stems_6_htdemucs` | `htdemucs_6s.yaml` |

- ถ้า preset ไหนไม่มีใน `state.presets` (worker ยังไม่ส่งมา) → ซ่อนตัวเลือกนั้น อย่า hardcode ว่ามี
- สถานะ "พร้อมใช้ / ดาวน์โหลดครั้งแรกที่ใช้" มาจาก `p.downloaded` เดิม
- `state.activeCategory` + `state.selectedModel` ยังเป็นแหล่งความจริงเหมือนเดิม — UI ใหม่แค่ set สองค่านี้
- จำ mode/quality/format ล่าสุดไว้ใน `localStorage` (`uvr.mode`, `uvr.quality`, `uvr.format`)

### 5.6.1 เลือกโมเดลเอง (โหมดขั้นสูง) — ดีไซน์ใน `ThMain.dc.html` (กด "ดูโมเดลทั้งหมด" ใน Play)
- **ทางเข้า 2 ทาง:** ลิงก์ "ดูโมเดลทั้งหมด" ใต้ `.seg` คุณภาพ และเมนู ⋯ → "เลือกโมเดลเอง…"
- **หน้าต่าง** `#model-dialog` (ใช้ `<dialog>` + `showModal()` ได้ หรือ div overlay): `.glass` กว้าง ≤780, r28, overlay `rgba(0,0,0,.55)` + blur 10
  - หัว: "เลือกโมเดลเอง" + คำอธิบาย + ปุ่มปิด (Esc ปิดได้ด้วย)
  - `.seg` [เสียงร้อง + ดนตรี | แยกเครื่องดนตรี] = category
  - grid 2 คอลัมน์ ของ `.choice` (render จาก `state.presets` จริง ทุกตัวใน category) แต่ละใบ: ชื่อสั้น + ป้าย (ป้าย "แนะนำ" = พื้นขาวตัวดำ, อื่นๆ = glass) + คำอธิบายไทย 1–2 บรรทัด + "N แทร็ก · พร้อมใช้/ดาวน์โหลดครั้งแรกที่ใช้"
  - ท้าย: "แอปจะจำโมเดลนี้ไว้ใช้ครั้งต่อไป" · ปุ่ม ghost "กลับไปใช้ที่แนะนำ" · ปุ่ม primary "ใช้โมเดลนี้" (เลือกการ์ด = แค่ pending, กด "ใช้โมเดลนี้" ถึงจะ apply)
- **หลัง apply:**
  - ถ้าเป็น 1 ใน 4 ตัวในตาราง 5.6 → กลับเป็นโหมดง่าย + เลือก quality ให้ตรง
  - ถ้าไม่ใช่ → เก็บ `state.customPresetId` + `localStorage uvr.customPreset`; `.seg` คุณภาพไม่มีอันไหนถูกเลือก; ใต้ seg แสดงกล่องฟ้าอ่อน "เลือกโมเดลเองอยู่ · {ชื่อ}" + "เปลี่ยน" + "ใช้ที่แนะนำ"
  - กดการ์ด mode หรือ quality ใน ② = ยกเลิก custom
- **เปลี่ยนทีหลัง (หลังแยกเสร็จ):** เลือกโมเดลใหม่ได้ตลอด แล้วกด "แยกเสียงอีกครั้ง" — ผลลัพธ์เก่าไม่ถูกลบ (worker เขียนลงโฟลเดอร์ใหม่ตามชื่อโมเดลอยู่แล้ว ให้ตรวจสอบก่อน)
- จำนวนเลนตาม `preset.stems.length`: 6 → สูง 90, 4 → 128, 2 → 150
- คำอธิบายไทยของแต่ละ preset (ใส่เป็น key `preset.<id>.name/.tag/.desc` ใน strings.json, fallback = `description` จาก worker):

| id | ชื่อสั้น | ป้าย | คำอธิบาย |
|---|---|---|---|
| vocal_bs_roformer | BS-RoFormer ViperX | แนะนำ | แยกเสียงร้องกับดนตรีได้สะอาดและสมดุล ใช้ได้กับเพลงส่วนใหญ่ |
| vocal_ensemble_max | Ensemble Max | สะอาดที่สุด · ช้ากว่า | รัน 2 โมเดลแล้วรวมกัน เสียงร้องเต็ม ดนตรีหลุดเข้ามาน้อยที่สุด |
| vocal_bs_revive_v3e | Revive v3e | เสียงร้องธรรมชาติ | เสียงร้องฟังเป็นธรรมชาติ ปลายเสียงโปร่ง ดนตรีที่เหลือยังสะอาด |
| vocal_mel_bleedless | Mel-Band Bleedless | อะแคปเปลลา | ดนตรีแทบไม่หลุดเข้ามาในเสียงร้อง เหมาะดึงเสียงร้องเปล่าๆ |
| vocal_fast_onnx | Kim Vocal 2 | เร็ว · ทุกเครื่อง | โมเดลเล็ก 66 MB เร็วกว่ามากบนเครื่องสเปกต่ำหรือไม่มีการ์ดจอ NVIDIA |
| stems_6_bs_roformer_sw | BS-RoFormer SW | แนะนำ | แยก 6 แทร็กได้ชัดที่สุด ร้อง กลอง เบส กีตาร์ เปียโน อื่นๆ |
| stems_6_htdemucs | HTDemucs 6s | เร็ว | 6 แทร็กแบบเร็ว คุณภาพรองลงมา |
| stems_4_htdemucs_ft | HTDemucs FT | 4 แทร็ก · แม่นยำ | ร้อง กลอง เบส อื่นๆ แยกได้แม่น เหมาะงานที่ไม่ต้องการกีตาร์/เปียโนแยก |
| stems_4_htdemucs_fast | HTDemucs Fast | 4 แทร็ก · เร็วมาก | เร็วกว่าประมาณ 4 เท่า เหมาะโน้ตบุ๊กหรือการ์ดจอไม่แรง |

- `#preset-list` เดิม: ย้ายเข้าไปเป็นเนื้อหาของ dialog นี้ (id เดิมคงไว้) แทนที่จะอยู่ใน sidebar

### 5.7 ล็อกขั้นตอน
- ยังไม่มีไฟล์ → การ์ด ② ใส่ `.is-locked` + ข้อความ `step2.locked`, ปุ่ม separate disabled (logic disabled เดิมมีแล้ว)
- ระหว่างแยก (`state.isSeparating`) → การ์ด ② ล็อก, topbar pill เป็น `pill-busy` + `status.gpu.busy`, แสดง `#processing-card` และ skeleton lanes ตามจำนวน stem ของ preset, sync % จาก event progress เดิม
- ข้อความ progress: แปลง `stage` (`downloading|loading|separating|saving|done`) เป็นข้อความไทย/อังกฤษผ่าน strings — **อย่าแสดง message ดิบจาก tqdm/log ให้ผู้ใช้ทั่วไป** (ใส่ใน `title` ได้)

### 5.8 i18n (ไทยเป็นค่าเริ่มต้น)
```js
let STRINGS = {}; let LANG = localStorage.getItem("uvr.lang") || "th";
async function loadStrings() { STRINGS = await (await fetch("strings.json")).json(); applyI18n(); }
function t(key, vars = {}) {
  const s = STRINGS[LANG]?.[key] ?? STRINGS.en?.[key] ?? key;
  return s.replace(/\{(\w+)\}/g, (_, k) => vars[k] ?? "");
}
function applyI18n(root = document) {
  document.documentElement.lang = LANG;
  root.querySelectorAll("[data-i18n]").forEach((el) => (el.textContent = t(el.dataset.i18n)));
  root.querySelectorAll("[data-i18n-title]").forEach((el) => (el.title = t(el.dataset.i18nTitle)));
  root.querySelectorAll("[data-i18n-aria]").forEach((el) => el.setAttribute("aria-label", t(el.dataset.i18nAria)));
}
// สลับภาษา: LANG = x; localStorage.setItem("uvr.lang", x); applyI18n(); แล้ว re-render presets + stem lanes
```
ทุกข้อความที่ app.js เขียนเอง (toast, label ปุ่ม play, progress, mix-summary, gpu-label) ต้องผ่าน `t()`

---

## 6. `styles.css`
เขียนใหม่ทั้งไฟล์บนพื้นฐาน `theme.css` (โหลด theme.css ก่อน) ลบ token เดิม (`--accent #f59e0b`, `--cyan` ฯลฯ) ออกทั้งหมด
ค่าที่ต้องตรงกับดีไซน์ (ดูใน `ThMain.dc.html`): ขนาดฟอนต์ 12–15px (หัวข้อขั้น 14/600, ชื่อเลน 14.5/600, ข้อความรอง 12–13 `#8e8e96`–`#a4a4ac`), Thai line-height ≥ 1.5

---

## 7. Checklist ตรวจงาน
- [ ] เปิดแอปครั้งแรกเป็นภาษาไทย, สลับ EN แล้วจำค่าหลังเปิดใหม่
- [ ] ไม่มีสีส้ม/ฟ้าเดิมหลงเหลือ (ค้น `f59e0b`, `06b6d4` ต้องไม่เจอ)
- [ ] ฟอนต์ไทยเป็น Anuphan แม้ปิดเน็ต
- [ ] ลากไฟล์ → ขั้น ② ปลดล็อก → เลือก mode/quality → แยก → progress การ์ดกลางจอ → mixer
- [ ] mode "เสียงร้อง + ดนตรี" ได้ 2 เลน (สูง 150), "แยกทุกเครื่อง" ได้ 6 เลน
- [ ] ปุ่ม ปิด/เดี่ยว, ปุ่ม 1–6, Space, O, R ทำงานเหมือนเดิม
- [ ] A/B 2 ปุ่ม sync กับปุ่ม O
- [ ] Export mix, Clear VRAM (ในเมนู ⋯), Output folder ยังทำงาน
- [ ] หน้าต่าง 1020×680 ไม่มีอะไรล้น/ซ้อน
- [ ] `prefers-reduced-motion` ปิดแอนิเมชัน

---

## 8. สถานะงาน (handoff summary)
- ✅ ดีไซน์ EN 3 จอ + ไทยแบบใช้ง่าย 3 จอ บน canvas (ลิงก์ด้านบน) + หน้าต่างเลือกโมเดลเอง + คลื่นเสียงแบบต่อเนื่องสไตล์ wavesurfer + hover preview ใน ThMain
- ✅ `theme.css`, `strings.json`, โลโก้ พร้อมใช้
- ⏳ ยังไม่ได้แก้ `ui/index.html`, `ui/styles.css`, `ui/app.js` — เริ่มจากหัวข้อ 3 → 4 → 6 → 5 ตามลำดับ
- ⚠️ ปุ่ม "ยกเลิก" ระหว่างแยกเสียง: ยังไม่ได้เช็คว่า Rust/worker มีคำสั่ง cancel หรือไม่ — ถ้าไม่มี ให้ซ่อนปุ่มไว้ก่อน อย่าเพิ่ม backend เองโดยไม่ถาม
- ⚠️ ความยาวเพลง/ชื่อไฟล์ในดีไซน์เป็นข้อมูลตัวอย่าง ของจริงมาจาก `AudioInfo`
