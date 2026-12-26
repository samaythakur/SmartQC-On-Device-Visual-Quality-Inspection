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
6. [Terms and takeaways](#terms-and-takeaways)
7. [Run it on your computer](#run-it-on-your-computer)
8. [What is in this repository](#what-is-in-this-repository)

**Short on time?** Read [At a glance](#at-a-glance). New words are explained in [Terms and takeaways](#terms-and-takeaways).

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
- Compile for Snapdragon laptops with Qualcomm’s own tools.

### Who it is for

- Small bakeries and food producers that check products by eye.
- Workshops that can’t justify an industrial inspection line.
- This is my starting assumption. I have not interviewed users yet.

### Why it runs on the laptop

- It keeps working without internet.
- There is no cost for each scan.
- Production photos stay with the business.
- A Snapdragon NPU should use less power than a CPU. I have not measured that yet.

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

### Getting it ready for Snapdragon

- Exported the model to ONNX as one file, with a fixed photo size of 224 × 224.
- Sent it to Qualcomm AI Hub to compile for a Snapdragon X Elite laptop. The job finished with the status Results Ready.
- The app’s menu lists both CPU and NPU, but the NPU option is not connected yet. Every check runs on the CPU.
- My laptop has no Snapdragon chip, so the NPU version is compiled but not run.

![Qualcomm AI Hub showing the finished compile job for Snapdragon X Elite](Images/aihub_success.png)

*The finished compile job in Qualcomm AI Hub.*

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

### Training settings, in full

<details>
<summary><b>Show the training settings</b></summary>

| Setting | Value |
|---|---|
| **Base model** | MobileNetV2, already trained on ImageNet |
| **What was trained** | The whole network, with a new last layer for two classes |
| **Photo size** | 224 × 224 |
| **Photos at a time (batch size)** | 16 |
| **Passes through the data (epochs)** | 12 |
| **Optimizer and learning rate** | Adam, 0.0001 |
| **Loss function** | Cross-entropy |
| **Random changes to training photos** | Left-right flip, up to 10° rotation, brightness and contrast |
| **Random seed** | 42, so the split can be repeated |

</details>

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

| Compared | Windows app | Web demo |
|---|---|---|
| **Why it exists** | The real product: works with no internet | Lets anyone try the model without installing it |
| **Built with** | PyQt5 | Streamlit |
| **Runs on** | The laptop’s CPU | An online server’s CPU |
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

### Scores by class

| Class | Precision | Recall | F1 | Photos |
|---|---|---|---|---|
| **Good (fresh)** | 0.980 | 1.000 | 0.990 | 50 |
| **Defective (moldy)** | 1.000 | 0.987 | 0.994 | 79 |

Precision: when it says defective, how often is it right? Recall: of all moldy slices, how many did it find? The one mistake was a moldy slice called good.

ROC-AUC, which measures how well the two classes separate, is 0.9997. These scores are for the original 129 photos, including the 31 with copies, so they are a best case.

### Training run, in full

<details>
<summary><b>Show the score after each of the 12 epochs</b></summary>

| Epoch | Training loss | Training accuracy | Validation accuracy |
|---|---|---|---|
| **1** | 0.2621 | 90.2% | 98.4% |
| **2** | 0.1234 | 95.6% | 99.2% |
| **3** | 0.0647 | 97.7% | 99.2% |
| **4** | 0.0595 | 98.1% | 98.4% |
| **5** | 0.0374 | 99.2% | 98.4% |
| **6** | 0.0208 | 99.4% | 98.4% |
| **7** | 0.0169 | 99.4% | 97.7% |
| **8** | 0.0135 | 99.6% | 98.4% |
| **9** | 0.0538 | 99.2% | 98.4% |
| **10** | 0.0698 | 97.7% | 98.4% |
| **11** | 0.0220 | 99.0% | 96.9% |
| **12** | 0.0202 | 99.6% | 98.4% |

The best validation result came at epoch 2. Later passes raised the training score but not the validation score, so more training was not helping. The saved model is the best one, not the last.

</details>

### Batch run of 352 moldy photos, in full

<details>
<summary><b>Show the batch run and why it is not a fair test</b></summary>

| Result | Photos |
|---|---|
| **Marked defective** | 343 |
| **Marked uncertain, below 70% confidence** | 6 |
| **Wrongly marked good** | 3 |

That is 97.4%, but all 352 photos come from the same dataset used to train and check the model. It shows that batch mode works. It does not show how the model does on new photos.

Typical time was 4.5 ms per photo on a laptop CPU.

</details>

![The app showing a heatmap over the moldy part of a slice](Images/gradcam_result.png)

*Red marks what influenced the decision most.*

### Limits

- The validation photos were also used to pick the best epoch, so a fresh test set is still needed.
- The model compiled for the Snapdragon NPU, but every result here is from a laptop CPU.
- The checked set is small: 98 photos. A real product needs far more, from different kitchens and lighting.
- It knows only bread, and only good or defective.

### What I would do next

- Remove duplicate photos before splitting, then collect a separate test set from a real kitchen or bakery.
- Run it on Snapdragon hardware and measure speed.
- Try it with a few food producers before adding more products.
- Later: name the type of defect, add other products such as produce or packaging, and combine results from several stations.

### Report corrections

| The report says | The project files show |
|---|---|
| **359 fresh and 290 moldy photos** | 297 fresh and 352 moldy. The total of 649 is right |
| **The 352-photo batch was independent of the training data** | All 352 photos are in the project’s own dataset |
| **The model was quantized** | It was compiled for Snapdragon, not quantized |

I checked the project again after submitting the report. This page uses the corrected facts.

## Terms and takeaways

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
| **Epoch** | One full pass through the training photos |
| **Precision and recall** | Precision: how often a “defective” call is right. Recall: how many moldy slices were found |
| **Quantization** | Storing a model in smaller numbers so it runs faster. Not done here yet |

### What I learned

- Check for repeated photos before splitting the data. Copies in both sets make a model look better than it is.
- A model that can say “I’m not sure” is more useful than one that always answers.
- Knowing which mistake costs more should shape the product. Here, passing moldy bread is worse than checking good bread twice.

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
