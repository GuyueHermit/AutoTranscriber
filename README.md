# AutoTranscriber 2.2

离线钢琴独奏转录。用多分辨率频谱、琴弦分音模型与非负稀疏优化估计琴键，再单独推断节奏、双手和声部。转录时无需联网、AI 接口、神经网络、训练集或模型权重。

[五线谱样张](reports/four_chords.pdf) · [可编辑的 MusicXML](reports/four_chords.musicxml) · [演奏 MIDI](reports/four_chords.mid) · [对照实验与局限](reports/README.md)

2.2 是首个在完整真人钢琴独奏上做版本对照的版本。它按演奏密度调整重击和音尾检测。建议先导出 MusicXML 初稿，再在 MuseScore 中检查时值、错音、分手和踏板。

**真人录音实测**　最终留出的四段录音上，2.1 → 2.2 起音 F1 为 **47.69% → 50.41%**，同时要求起止正确时为 **12.63% → 18.56%**。新版漏音更少，误报更多。完整 14 段的逐曲结果、标注局限及复现方式见[评测报告](reports/README.md)。其中 10 段用于开发或诊断。录音为公版演奏，标注来自乐谱 MIDI 的时间对齐。

## 快速开始

建议 Python 3.10–3.14，依赖安装在项目虚拟环境。以下为 Windows PowerShell 示例。

```powershell
git clone https://github.com/GuyueHermit/AutoTranscriber.git
cd AutoTranscriber
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py -i test_audio/four_chords.wav --html
```

macOS 和 Linux 将解释器换为 `.venv/bin/python`。下面的命令默认已激活虚拟环境。输入首选 WAV、FLAC，其他格式取决于本机 libsndfile 的解码支持。若无法读取 M4A，可先用本地 FFmpeg 转成 WAV。

```bash
python main.py -i solo.wav -o results/solo.mid --html
python main.py -i solo.wav -o results/take2 --tempo 96 --meter 3/4 --no-pedal
```

### 输出

默认在输入文件旁生成 `<文件名>.piano.*`。已有输出受保护，确认要覆盖时加 `--force`。输入文件永远不作为输出。

| 扩展名 | 内容 |
| --- | --- |
| `.mid` | 演奏时间、估计力度、可选的延音踏板 CC64。保留录音时间轴，使用一个全局速度和拍号 |
| `.musicxml` | 适合导入 MuseScore 继续编辑的双谱表，含左右手、声部、休止符、连线和估计的调号 |
| `.json` | 以秒计的音符、置信度、踏板区间、拍点、小节线和调音偏移，置信度仅表示相对证据强度 |
| `.html` | 加 `--html` 生成离线诊断页，显示实测频谱、重建谱、残差、88 键激活、卷帘、力度和踏板。文件不嵌入音频 |
| `.pdf` | 加 `--pdf` 从 MusicXML 排版，需下述可选后端 |

### PDF

安装 MuseScore 并让可执行文件位于 PATH 中，或使用 `--musescore "完整路径"`。也可用已测试的 Python 后端 Verovio + PyMuPDF。

```bash
python -m pip install -r requirements-pdf.txt
python main.py -i test_audio/four_chords.wav -o results/example --pdf --html
```

优先使用 MuseScore。两种排版引擎的字形与分页可能不同。PDF 转换失败时，已生成的 MIDI、MusicXML、JSON 和 HTML 会保留。

### 可调参数

| 参数 | 作用 |
| --- | --- |
| `--sensitivity 1.0` | 0.25–3.0。弱音漏检时可试 1.2，杂音多时可试 0.8 |
| `--cents 0` | 相对 A440 偏移的音分数，默认由谱峰自动估计，范围 ±100 |
| `--tempo 96` | 固定每分钟四分音符数。默认估计初始速度，记谱时允许局部拍点漂移 |
| `--meter 6/8` | 指定拍号。默认在 2/4、3/4、4/4、6/8 中估计，太短时回退至 4/4 |
| `--no-pedal` | 关闭推测性踏板标记和 CC64 |
| `--no-convolution` | 全程仅用静态分音模板，省去衰减模板求解。仍有稀疏和时间正则项 |
| `--piano` | 保留旧命令兼容性，2.x 始终采用钢琴路径 |

## 算法

1. **声学分析**。声道合并时检查反相抵消，去直流并重采样到 24 kHz。每 10 ms 计算一个时刻，使用 512 至 16384 点六种 Hann 窗，按频率选择分辨率。对数轴每半音 4 点，观测从 27.5 Hz 到约 9.4 kHz。短窗给出独立的起音线索。
2. **琴键字典**。88 个候选基音覆盖 A0–C8。以谱峰圆均值估计全局调音偏移。高音区另加最多 28 音分的渐进伸展。分音使用刚性弦近似 `f_h = h f_1 sqrt((1+B h²)/(1+B))`。音区权重、非谐性和衰减参数采用经验近似。
3. **多帧求解**。用非负 FISTA 最小化半平方频谱误差、加权 L1 激活和相邻帧差的平方惩罚。静态路径使用 `W_attack H`。动态路径使用 `0.72 W_attack H + W_decay (H * k)`，衰减核在接下来四帧取 0.13、0.08、0.045、0.025。按 12 秒分块，每侧保留最多 320 ms 上下文。静音后的起音以静态解为主，能量连续约 350 ms 后平滑转为动态解。激活与重建谱共享混合权重。
4. **音符事件**。根据局部能量、频谱平坦度和分音支持筛选琴键。连续发声时用起音前后的谱差找回被强音掩盖的弱音。快速段额外分解相隔 130 ms 的正频谱差，结合各键能量上升，减少把新按键错当成余响的情况。若同键事件相接且分音继续衰减，就合并为一个音。按每个音自身的衰减跟踪音尾，遇同键重击则截断。
5. **踏板**。追踪跨越多批按键的旧音，检查衰减、共同释放和短窗静音，排除同音重击造成的假释放和通常没有制音器的极高音。输出是开关式 CC64 建议，不修改识别出的音符。混响或手指连奏可能产生误判，稀疏踏板可能漏掉。
6. **记谱**。局部起音间隔投票、拍点跟踪、强拍评分和调性轮廓给出乐理参数。节拍推断考虑弱起和残缺小节。按音域、手跨度和前后连续性用动态规划分配双手。二进制时值及部分三连音量化、同声部和弦与跨小节延音线写入 MusicXML。三连音仅影响所在声部。极密集段可能缩短旧音尾。

## 验证与使用边界

```bash
python -m unittest discover -s tests -v
python benchmark.py /path/to/wav_midi_pairs --json metrics.json --ablate
python evaluate_musicnet.py ../piano-pairs --download --split dev --json ../dev.json
```

最后一条命令会联网下载三首公版测试录音及其时间标注。普通转录全程离线。同名 WAV/FLAC 与 MIDI 可放在多层子目录中。复现原版对照、音频来源和逐文件统计见[实验记录](reports/README.md)。当前版本只覆盖纯钢琴。旧版分轨、人声和其他实验路径可在 [v1 基线](https://github.com/GuyueHermit/AutoTranscriber/tree/c7b7981f002ba8f136b1d970022424ffce2543a2) 查阅。

程序不会从录音直接知道机械松键时刻或真实踏板深度。节拍、调号、分手与声部是可编辑的推断结果。自由速度、强踏板、远距离录音和连续弱奏需要人工复核。诊断页展示的残差是幅度谱差值。处理长音频时，完整频谱、重建谱和激活矩阵均驻留内存，内存需求随录音时长增长。
