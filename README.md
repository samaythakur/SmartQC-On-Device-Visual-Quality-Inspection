# SmartQC: On-Device Visual Quality Inspection

**A Windows app that finds mold on bread from a photo, shows what it looked at, and asks a person when it isn’t sure.**

[Web demo](https://smartqc-on-device-visual-quality-inspection.streamlit.app/) | [Report](SmartQC_Project_Report.pdf) | [Slides](SmartQC_Pitch.pdf) | [Video](https://samaythakur.vercel.app/media/smartqc_video.mp4) | [Project page](https://samaythakur.vercel.app/#smartqc)

| Made for | When |
|---|---|
| Qualcomm Snapdragon AI Lab Build & Present Challenge | September 2026 |

## Contents

1. [At a glance](#at-a-glance)
2. [See it work](#see-it-work)
3. [Understand the project](#understand-the-project)
4. [How it works](#how-it-works)
5. [Decisions and results](#decisions-and-results)
6. [Study guide](#study-guide)
7. [Run it on your computer](#run-it-on-your-computer)
8. [What is in this repository](#what-is-in-this-repository)

**Short on time?** Read [At a glance](#at-a-glance). **Studying it?** Go in order, then answer the questions in the [Study guide](#study-guide) without looking.

## At a glance

- **Problem:** Small food producers check quality by eye. Inspection machines cost too much, and cloud AI sends their photos off-site.
- **What I did:** Took it from problem definition to a trained model, a working Windows app and a written report.
- **Result:** 97 of 98 photos it had not trained on classified correctly. Unsure results go to a person.
- **Limit:** Trained and tested on bread only, and not yet run on a Snapdragon NPU.
- **Tools:** Python, PyTorch, ONNX, Qualcomm AI Hub, PyQt5, OpenCV, scikit-learn, SQLite

## See it work

[![SmartQC checking a moldy slice of bread, then showing the heatmap and a batch run](Images/demo.gif)](https://samaythakur.vercel.app/media/smartqc_video.mp4)

*The Windows app, sped up 8 times. [Watch the full video](https://samaythakur.vercel.app/media/smartqc_video.mp4).*

### Try it yourself

1. Open [moldy_bread_slice.jpg](Images/moldy_bread_slice.jpg) and press the download button.
2. Open the [web demo](https://smartqc-on-device-visual-quality-inspection.streamlit.app/). It may take a minute to start.
3. Upload the photo and press **Run Inspection**. It should say **Defective**.

[<img src="Images/web_demo.jpg" alt="The web demo marking the sample photo as defective" width="700">](https://smartqc-on-device-visual-quality-inspection.streamlit.app/)

*The web demo after checking the sample photo. This photo is also in the training dataset, so it shows how the demo works, not how accurate it is. Photo: [Slice of bread with mould (1)](https://commons.wikimedia.org/wiki/File:Slice_of_bread_with_mould_%281%29.jpg) by Vincent van Zeijst, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), resized.*

## Understand the project

### In simple words

Small food makers usually check their products by eye. People get tired and miss things. Machines that do this are expensive, and online AI services need your photos sent to someone else’s computer.

So I built SmartQC, an app that runs on a normal laptop with no internet. You show it a photo of bread, and it says good or defective. It also shows which part of the photo made it decide.

If it isn’t sure, it says so and leaves the decision to a person. On 98 photos it had not trained on, it made one mistake. Next, I would test it on fresh photos from a real kitchen.

### Problem

Checking food by eye is slow and depends on attention. Industrial inspection hardware is out of reach for small producers. Cloud AI adds delay, a cost for every scan, and production photos leaving the site.

The goal was a tool that runs fully on a laptop the business might already own.

### What success looked like

- Tell good bread from moldy bread reliably.
- Work with no internet connection.
- Show why it made each decision.
- Handle a whole folder of photos, not just one.

## How it works

### From photo to decision

```mermaid
flowchart TD
    S0["<b>Capture</b><br/>Webcam frame or uploaded photo"]
    S1["<b>Prepare</b><br/>Resize to 224 × 224 and normalize"]
    S2["<b>Classify</b><br/>MobileNetV2 model through ONNX Runtime"]
    S3["<b>Check confidence</b><br/>Below 70% is marked uncertain"]
    S4["<b>Show and log</b><br/>Result, heatmap and saved history"]
    S0 --> S1 --> S2 --> S3 --> S4
```

### What the app can do

| Feature | What it does |
|---|---|
| **Live or uploaded photo** | Checks a webcam frame or a photo, and shows the label, confidence and time taken |
| **Confidence threshold** | A slider from 50% to 99%. Anything below it is marked Uncertain instead of being guessed |
| **Batch inspection** | Checks a whole folder, shows a summary and exports a CSV file |
| **Heatmap (Grad-CAM)** | Shows which part of the photo influenced the decision |
| **History** | Saves the time, label, confidence and speed of each check on the laptop |
| **Defect-rate trend** | Charts how the share of defective items changes over time |

### How I built it

- Data: 649 labeled photos, 297 fresh and 352 moldy, split 80/20 with a fixed random seed.
- Training: fine-tuned an ImageNet-trained MobileNetV2 for 12 epochs with Adam, using small flips, rotations and color changes. Kept the best epoch.
- Export: converted the model to ONNX and compiled it for Snapdragon X Elite with Qualcomm AI Hub.
- App: built the PyQt5 desktop app with live inspection, batch mode, CSV export, and history stored in SQLite.

### Step by step

| Step | What was done |
|---|---|
| **1. Collect** | 649 labeled photos in two folders: 297 fresh, 352 moldy |
| **2. Split** | 520 for training and 129 for validation, with a fixed random seed of 42 |
| **3. Prepare** | Resize to 224 × 224 and normalize colors the way the pretrained model expects |
| **4. Vary** | Small random flips, 10° rotations, and brightness and contrast changes, on training photos only |
| **5. Train** | 12 passes, 16 photos at a time, Adam optimizer, learning rate 0.0001 |
| **6. Choose** | Kept the version with the best validation accuracy |
| **7. Export** | Converted from PyTorch to ONNX so it runs without the training code |
| **8. Compile** | Compiled for Snapdragon X Elite in Qualcomm AI Hub |
| **9. Build the app** | Live view, uncertainty slider, heatmap, history, folder check and CSV export |
| **10. Check again** | Found repeated photos and measured without them |

### Tools and why each one is there

| Tool | Used for |
|---|---|
| **PyTorch, torchvision** | Training MobileNetV2, which had already learned from ImageNet |
| **ONNX, ONNX Runtime** | Running the model without the training code |
| **Qualcomm AI Hub** | Compiling the model for Snapdragon X Elite |
| **PyQt5** | The Windows app |
| **OpenCV, Pillow** | Reading and preparing photos |
| **SQLite** | Saving the inspection history |
| **scikit-learn, matplotlib** | Measuring results and drawing charts |
| **Streamlit** | The web demo |

### Why there are two versions

|  | Windows app | Web demo |
|---|---|---|
| **Why it exists** | The real product: works with no internet | Lets anyone try the model without installing it |
| **Built with** | PyQt5 | Streamlit |
| **Runs on** | The laptop's CPU | An online server's CPU |
| **Model** | Same trained model, in ONNX format | Same trained model, in PyTorch |

Neither version has run on a Snapdragon NPU yet.

## Decisions and results

### Decisions and trade-offs

| Decision | Why |
|---|---|
| **MobileNetV2 instead of a larger model** | Small and fast enough for a laptop, and it needs less training data |
| **An uncertain result instead of a forced answer** | A wrong “good” is the costly mistake, so doubtful photos go to a person |
| **A heatmap for each result** | An operator can see what the model looked at before trusting it |
| **Everything stored locally** | No cost per scan, and photos never leave the site |

### Results

| Test | Result |
|---|---|
| **Original validation split, 129 photos** | 128 correct, 99.2% |
| **Same split without copies, 98 photos** | 97 correct, 99.0% |
| **Moldy slices in that set, 58 photos** | 54 caught, 3 sent to a person, 1 missed |
| **Fresh slices in that set, 40 photos** | None wrongly rejected |

Some photos appeared more than once in the dataset, so 31 validation photos had a copy or near copy in the training set. The 98-photo result leaves those out.

An earlier batch run marked 343 of 352 moldy photos as defective. Most of those photos were also used for training, so I don’t count it as an independent test.

**Other measurements**

| Measure | Value |
|---|---|
| **ROC-AUC on the 129 photos** | 0.9997, where 1 is perfect |
| **Qualcomm AI Hub** | Compile job `jpe782z15` finished for Snapdragon X Elite CRD |

![The app showing a heatmap over the moldy part of a slice](Images/gradcam_result.png)

*Red marks what influenced the decision most.*

### Limits

- The validation photos were also used to pick the best epoch, so a fresh test set is still needed.
- The model compiled for the Snapdragon NPU, but every result here is from a laptop CPU.
- It knows only bread, and only good or defective.

### What I would do next

- Remove duplicate photos before splitting, then collect a separate test set from a real kitchen or bakery.
- Run it on Snapdragon hardware and measure speed.
- Try it with a few food producers before adding more products.

## Study guide

### Words to know

| Term | Plain meaning |
|---|---|
| **CNN** | Convolutional neural network: a model that learns patterns in images |
| **MobileNetV2** | A small CNN designed for phones and laptops |
| **Transfer learning** | Starting from a model that already knows general images, then teaching it a new task |
| **ONNX** | Open Neural Network Exchange: a common file format for models |
| **NPU** | Neural processing unit: a chip part made for running AI models |
| **Grad-CAM** | A heatmap of the image areas that influenced the decision |
| **Validation set** | Photos kept aside to check the model during training |

### What I learned

- Check for repeated photos before splitting the data. Copies in both sets make a model look better than it is.
- A model that can say “I’m not sure” is more useful than one that always answers.
- Knowing which mistake costs more should shape the product. Here, passing moldy bread is worse than checking good bread twice.

### Test yourself

Answer out loud first, then open the answer.

<details>
<summary><b>How do you know it didn’t just memorize the photos?</b></summary>

I removed validation photos that had a copy in the training set and measured again. It got 97 of the remaining 98 right. A fully separate test set is still needed.

</details>

<details>
<summary><b>Why is the uncertainty limit 70%?</b></summary>

It is a starting point, not a proven best value. The app has a slider from 50% to 99%, so each user can choose how careful it should be.

</details>

<details>
<summary><b>Why not use a cloud AI service?</b></summary>

Photos would leave the site, each scan would cost money, and it would stop working without internet.

</details>

<details>
<summary><b>Did it run on a Snapdragon chip?</b></summary>

The model compiled successfully for Snapdragon X Elite in Qualcomm AI Hub. The app itself has only run on a laptop CPU.

</details>

<details>
<summary><b>Has a real food producer used it?</b></summary>

Not yet. It was built for a challenge, and testing with real users is the next step.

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
