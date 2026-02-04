# 🤖 RoboVision Safety Assistant

An **AI + Robotics** project that turns camera images into **navigation decisions**.

It simulates a mobile robot that:
- Looks at a scene (image)
- Computes a **3×3 safety grid** (`safe / risky / blocked`)
- Uses:
  - A **rule-based expert policy**
  - And a **learned ML policy** (imitation learning)
- Chooses actions: `MOVE_FORWARD`, `ROTATE_LEFT`, `ROTATE_RIGHT`, `STOP`

---

## 🧠 What This Project Shows (Good for Hiring)

This project is designed to be portfolio-ready for entry-level **AI / ML / Robotics** roles:

- ✅ **Perception**: Basic computer vision pipeline (OpenCV, safety grid)
- ✅ **Robotics-style policy**: Rule-based navigation logic from safety representation
- ✅ **Imitation learning**: Generate dataset from expert → train ML model to imitate policy
- ✅ **Deployed policy**: Compare expert vs learned policy on real images
- ✅ **Clean code structure**: Modular Python files and clear responsibilities


> “I built a small robotics-inspired pipeline that uses camera input to compute safety zones, defines an expert navigation policy, then trains a model to imitate that policy and deploys it to make decisions from real images.”

---

## 🧱 Tech Stack

- **Python 3**
- **OpenCV** – image processing
- **NumPy** – data handling
- **Matplotlib** – visualization
- **scikit-learn** – ML model (RandomForest)
- **joblib** – model serialization

(PyTorch/TensorFlow can be added for a neural policy later.)

---

## 🗂 Project Structure

```text
robo-vision-safety-assistant/
│
├── main.py            # CLI entrypoint: load image, compute grid, compare actions
├── perception.py      # Image loading + safety grid computation
├── decision.py        # Rule-based navigation policy
├── decision_ml.py     # ML-based policy wrapper
├── dataset.py         # Generate imitation-learning dataset from expert policy
├── train_policy.py    # Train ML model from generated dataset
├── safety_policy_dataset.npz   # Generated dataset (X, y)
├── policy_model.pkl   # Trained ML policy model
├── requirements.txt
└── venv/              # Virtual environment (ignored by git)

⚙️ Setup
1️⃣ Create & activate virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

2️⃣ Install dependencies
pip install -r requirements.txt

3️⃣ (Re)Generate dataset (optional)

If you want to regenerate the imitation-learning dataset:

python dataset.py


This creates:

safety_policy_dataset.npz

4️⃣ Train the policy model
python train_policy.py


This trains a RandomForest classifier and saves:

policy_model.pkl

🧪 Run Inference on an Image

Place an image in the project root, e.g.:

test_scene.jpg

Then run:

python main.py --image test_scene.jpg


You’ll see:

Printed 3×3 safety grid

Rule-based action

ML-based action

A pop-up window with the image and actions in the title

Example output:

RoboVision Safety Assistant
Loading image: test_scene.jpg

Safety grid (top row = top of image):
['risky', 'safe', 'blocked']
['safe', 'safe', 'risky']
['blocked', 'risky', 'safe']

Rule-based action: ROTATE_LEFT
ML-based action:    ROTATE_LEFT

🧪 Imitation Learning Details

Expert Policy

Implemented in decision.py

Uses rule-based reasoning over grid cells:

Center column = forward path

Left/right columns = side options

Bottom row = near the robot (immediate collision risk)

Dataset Generation (dataset.py)

Randomly samples thousands of 3×3 safety grids

Uses expert policy to assign action labels

Encodes grids numerically:

safe → 0, risky → 1, blocked → 2

Model Training (train_policy.py)

Train/test split

RandomForest classifier

Reports accuracy + classification report

Saves model via joblib to policy_model.pkl

Policy Deployment (decision_ml.py + main.py)

Loads trained model

Converts real image → grid → ML-predicted action

Compares rule-based vs learned policy on real data

🚀 Future Extensions

Some great next steps (and talking points in interviews):

Replace RandomForest with a small neural network (PyTorch)

Use a real robotics stack (e.g. ROS) to subscribe to camera topics

Add depth estimation or segmentation instead of simple brightness heuristic

Simulate robot movement in a grid-world or Gazebo/Webots