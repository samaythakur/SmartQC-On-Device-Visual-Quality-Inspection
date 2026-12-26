# SmartQC: On-Device Visual Quality Inspection

SmartQC is a Windows app that looks at a photo of bread and says good or defective. It runs on a normal laptop with no internet, shows what it looked at, and asks a person when it isn’t sure. On 98 photos it had not trained on, it made one mistake.

[Web demo](https://smartqc-on-device-visual-quality-inspection.streamlit.app/) | [Report](SmartQC_Project_Report.pdf) | [Slides](SmartQC_Pitch.pdf) | [Video](https://samaythakur.vercel.app/media/smartqc_video.mp4) | [Project page](https://samaythakur.vercel.app/#smartqc)

| Made for | When | Tools |
|---|---|---|
| Qualcomm Snapdragon AI Lab Build & Present Challenge | September 2026 | Python, PyTorch, ONNX, Qualcomm AI Hub, PyQt5, OpenCV, scikit-learn, SQLite |

## See it work

[![SmartQC checking a moldy slice of bread, then showing the heatmap and a batch run](Images/demo.gif)](https://samaythakur.vercel.app/media/smartqc_video.mp4)

*The Windows app, sped up 8 times. [Watch the full video](https://samaythakur.vercel.app/media/smartqc_video.mp4).*

### Try it yourself

1. Open [moldy_bread_slice.jpg](Images/moldy_bread_slice.jpg) and press the download button.
2. Open the [web demo](https://smartqc-on-device-visual-quality-inspection.streamlit.app/). It may take a minute to start.
3. Upload the photo and press **Run Inspection**. It should say **Defective**.

[<img src="Images/web_demo.jpg" alt="The web demo marking the sample photo as defective" width="700">](https://smartqc-on-device-visual-quality-inspection.streamlit.app/)

*The web demo after checking the sample photo. This photo is also in the training dataset, so it shows how the demo works, not how accurate it is. Photo: [Slice of bread with mould (1)](https://commons.wikimedia.org/wiki/File:Slice_of_bread_with_mould_%281%29.jpg) by Vincent van Zeijst, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), resized.*

## The project, start to end

**1. The problem**

- Small food makers check products by eye.
- People get tired and miss things.
- Inspection machines cost too much, and cloud AI needs photos sent off-site.

**2. My idea**

- Do the whole check on a normal laptop, with no internet.
- Show the reason for each decision.
- Say “not sure” instead of guessing.

**3. How I built it**

- Data: 649 labeled photos, 297 fresh and 352 moldy.
- Model: MobileNetV2, already trained on everyday pictures, then trained further on bread.
- App: a Windows app in Python for webcam, one photo or a whole folder.
- Below 70% confidence, a person decides.

**4. A problem I found**

- Some photos were in the dataset more than once.
- 31 test photos had a copy in the training set, so I removed them and tested again.

**5. The result**

- 97 of 98 photos right.
- No fresh slice rejected.
- One moldy slice called good.

**6. What is missing**

- It knows only bread, and the test was small.
- It is compiled for Snapdragon laptops but has not run on one.
- Next: test on new photos from a real kitchen.

**7. What I learned**

- Check for repeated data before trusting a score.
- “Not sure” is better than a wrong answer.

## In one picture

```mermaid
flowchart TD
    S0["<b>Capture</b><br/>Webcam frame or uploaded photo"]
    S1["<b>Prepare</b><br/>Resize to 224 × 224 and normalize"]
    S2["<b>Classify</b><br/>MobileNetV2 model through ONNX Runtime"]
    S3["<b>Check confidence</b><br/>Below 70% is marked uncertain"]
    S4["<b>Show and log</b><br/>Result, heatmap and saved history"]
    S0 --> S1 --> S2 --> S3 --> S4
```

## Questions and answers

Click a line to open it.

<details>
<summary><b>What questions</b></summary>

**What does SmartQC do?**<br>
It looks at a photo of bread and says good, defective or uncertain. It also shows which part of the photo it looked at.

**What data did you use?**<br>
649 labeled photos: 297 fresh and 352 moldy. 520 were for training and 129 for validation.

**What mistake did it make?**<br>
One moldy slice was called good. That is the costly kind of mistake, because bad food would pass.

**What was your own part?**<br>
All of it: the problem, the data split, the training, the app and the report.

</details>

<details>
<summary><b>Why questions</b></summary>

**Why MobileNetV2?**<br>
It is small and fast, so it runs on a laptop CPU. It also needs less training data, because it already knows everyday pictures.

**Why not use cloud AI?**<br>
Photos would leave the site, each scan would cost money, and it would stop without internet.

**Why is the limit 70%?**<br>
It is a starting point, not a proven best value. The user can move it from 50% to 99%.

**Why does the report say 97.4% on real-world photos?**<br>
That run used photos from my own dataset, so it isn’t a fair test. The result I stand by is 97 of 98.

</details>

<details>
<summary><b>How questions</b></summary>

**How does it work, step by step?**<br>
Take a photo, resize it to 224 × 224, run the model, check the confidence, then show and save the result.

**How do you know it didn’t memorize the photos?**<br>
I removed test photos that had a copy in training and measured again: 97 of 98. A fully separate test set is still needed.

**How fast is it?**<br>
About 4.5 milliseconds per photo on a laptop CPU.

**How does the heatmap work?**<br>
It uses Grad-CAM, which marks the parts of the photo that influenced the decision most.

</details>

<details>
<summary><b>What if questions</b></summary>

**What if the photo is not bread?**<br>
It would still try to choose good or defective, because it knows only those two. I would add a check for “not bread”.

**What if the light is bad?**<br>
It may be wrong or unsure. I haven’t tested it in different lighting, so that comes next.

**What if a company wants it for another product?**<br>
I would collect labeled photos of that product and train again. The app stays mostly the same.

**What if you had more time?**<br>
I would build a new test set from a real kitchen, run it on Snapdragon hardware, and try it with a few food makers.

</details>

## More details

Click a line to open it.

<details>
<summary><b>What the app can do</b></summary>

| Feature | What it does |
|---|---|
| **Live or uploaded photo** | Checks a webcam frame or a photo, and shows the label, confidence and time taken |
| **Confidence threshold** | A slider from 50% to 99%. Anything below it is marked Uncertain instead of being guessed |
| **Batch inspection** | Checks a whole folder, shows a summary and exports a CSV file |
| **Heatmap (Grad-CAM)** | Shows which part of the photo influenced the decision |
| **History** | Saves the time, label, confidence and speed of each check on the laptop |
| **Defect-rate trend** | Charts how the share of defective items changes over time |

</details>

<details>
<summary><b>Decisions and trade-offs</b></summary>

| Decision | Why |
|---|---|
| **MobileNetV2 instead of a larger model** | Small and fast enough for a laptop, and it needs less training data |
| **An uncertain result instead of a forced answer** | A wrong “good” is the costly mistake, so doubtful photos go to a person |
| **A heatmap for each result** | An operator can see what the model looked at before trusting it |
| **Everything stored locally** | No cost per scan, and photos never leave the site |

</details>

<details>
<summary><b>Results</b></summary>

| Test | Result |
|---|---|
| **Original validation split, 129 photos** | 128 correct, 99.2% |
| **Same split without copies, 98 photos** | 97 correct, 99.0% |
| **Moldy slices in that set, 58 photos** | 54 caught, 3 sent to a person, 1 missed |
| **Fresh slices in that set, 40 photos** | None wrongly rejected |

Some photos appeared more than once in the dataset, so 31 validation photos had a copy or near copy in the training set. The 98-photo result leaves those out.

An earlier batch run marked 343 of 352 moldy photos as defective. Most of those photos were also used for training, so I don’t count it as an independent test.

</details>

<details>
<summary><b>Getting it ready for Snapdragon</b></summary>

- Exported the model to ONNX as one file, with a fixed photo size of 224 × 224.
- Sent it to Qualcomm AI Hub to compile for a Snapdragon X Elite laptop. The job finished with the status Results Ready.
- The app’s menu lists both CPU and NPU, but the NPU option is not connected yet. Every check runs on the CPU.
- My laptop has no Snapdragon chip, so the NPU version is compiled but not run.

</details>

<details>
<summary><b>Report corrections</b></summary>

| The report says | The project files show |
|---|---|
| **359 fresh and 290 moldy photos** | 297 fresh and 352 moldy. The total of 649 is right |
| **The 352-photo batch was independent of the training data** | All 352 photos are in the project’s own dataset |
| **The model was quantized** | It was compiled for Snapdragon, not quantized |

I checked the project again after submitting the report. This page uses the corrected facts.

</details>

<details>
<summary><b>Terms used</b></summary>

| Term | Plain meaning |
|---|---|
| **CNN** | Convolutional neural network: a model that learns patterns in images |
| **MobileNetV2** | A small CNN designed for phones and laptops |
| **Transfer learning** | Starting from a model that already knows general images, then teaching it a new task |
| **ONNX** | Open Neural Network Exchange: a common file format for models |
| **NPU** | Neural processing unit: a chip part made for running AI models |
| **Grad-CAM** | A heatmap of the image areas that influenced the decision |
| **Validation set** | Photos kept aside to check the model during training |
| **Epoch** | One full pass through the training photos |
| **Precision and recall** | Precision: how often a “defective” call is right. Recall: how many moldy slices were found |
| **Quantization** | Storing a model in smaller numbers so it runs faster. Not done here yet |

</details>

## Run it on your computer

You need Windows and Python 3. Run every command from the main project folder.

### 1. Install

```bat
python -m venv venv
venv\Scripts\activate
pip install -r app\requirements.txt
pip install torch torchvision onnx onnxscript
```

### 2. Prepare the model

The trained weights are in `streamlit_demo`. These commands turn them into the ONNX file that the app needs.

```bat
copy streamlit_demo\smartqc_weights.pt model\
python export_onnx.py
python verify_onnx.py
copy model\smartqc_model.onnx app\model\
copy model\smartqc_weights.pt app\model\
```

### 3. Start the app

```bat
cd app
python smartqc_main.py
```

### Run the web demo instead

```bat
pip install -r streamlit_demo\requirements.txt
streamlit run streamlit_demo\app.py
```

<details>
<summary><b>Train and test the model again</b></summary>

1. Unzip both files in `Dataset-Fresh & Mold Bread Images`. That folder should then hold two folders side by side, `Fresh Bread(Good Bread) Images` and `Mold Bread(Bad Bread) Images`, with the photos inside them.
2. Run `python train.py`. It saves the weights in `model`.
3. Run `pip install scikit-learn`, then `python eval_metrics.py` to see the results on the validation photos.
4. To compile for Snapdragon, get a Qualcomm AI Hub token, then run:

```bat
pip install qai-hub
qai-hub configure --api_token YOUR_TOKEN
python aihub_compile.py
```

</details>

## What is in this repository

| File or folder | What it is |
|---|---|
| [app](app) | The Windows app and the heatmap code |
| [streamlit_demo](streamlit_demo) | The web demo and the trained weights |
| [train.py](train.py) | Data split, model and training settings |
| [eval_metrics.py](eval_metrics.py) | Measures the model on the validation photos |
| [export_onnx.py](export_onnx.py), [verify_onnx.py](verify_onnx.py) | Convert the model to ONNX and check it |
| [aihub_compile.py](aihub_compile.py) | Compiles the model for Snapdragon |
| [list_devices.py](list_devices.py), [find_windows_device.py](find_windows_device.py) | Look up device names in Qualcomm AI Hub |
| [Batch results](app/smartqc_batch_results.csv) | Result and confidence for all 352 moldy photos |
| [Report](SmartQC_Project_Report.pdf) | Method, results and limits |
| Slides: [PDF](SmartQC_Pitch.pdf), [PowerPoint](SmartQC_Pitch.pptx) | The short presentation |

---

Built by [Samay Thakur](https://github.com/samaythakur). More projects on [samaythakur.vercel.app](https://samaythakur.vercel.app/).
