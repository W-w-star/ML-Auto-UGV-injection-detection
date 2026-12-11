# ML-Auto-UGV-injection-detection
A Machine Learning-powered Solution for Safe Autonomous Robotic Ground Navigation in Cyber-contested Environments.

### Dataset Collection
This folder contains the codes of control the robot in simulation and Datasets.

### Attack Generation
This folder contains the necessary files to generate PM and VD attack.

### Machine Learning
This folder contains the code for hyperparameters and training. These models are:

1. Random Forest 
2. Decision Tree 
3. K-Nearest Neighbors 
4. Multi-Layer Perceptron 
5. Support Vector Machine 

### Attack Visualization
This folder contains the video examples of attack.

### Real-time Experimentations
This folder contains three snapshots during live detection and decision

1. Authentic
2. Authentic injected with PM 
3. Authentic injected with VD 

### Robustness
This folder contains the code for robustness evaluation and noise-augmented training of the Random Forest classifier under Gaussian noise.

1. Robustness Evaluation: Evaluates the performance of the developed RF classifier under different SNR levels.
2. Robustness Training: Evaluates the effectiveness of noise-augmented training in improving the robustness of the RF classifier.
