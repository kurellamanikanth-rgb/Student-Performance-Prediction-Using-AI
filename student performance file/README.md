Student Grade Prediction System

I created this web app to predict a student's final mathematics grade (G3) out of 20. It uses a Random Forest regression model trained on a dataset with 395 student records and 15 student details that a school could access.

Tools used

HTML, CSS and JavaScript for the web page.

Python and Flask to run the app.

Scikit-learn to train the prediction model.

Project files

app.py: Runs the app and handles predictions

train_model.py: Trains and evaluates the model

requirements.txt: Lists the Python packages needed

data/student-mat.csv: Contains the student dataset

model/: Stores the trained model and its results

templates/index.html: Contains the web page and form

static/style.css: Adds colours and styling

static/script.js: Sends student details and displays the prediction

How to run the app

Open the Simple_Student_Grade_App folder in VS Code using File > Open Folder.

Open Terminal > New Terminal. The commands below are for Windows PowerShell.

Create a virtual environment:

python -m venv .venv

Activate it:

.\.venv\Scripts\Activate.ps1

Train the model:

python train_model.py

Start the app:

python app.py

Open http://127.0.0.1:5000 in your browser. Enter the student details and click Predict Final Grade to see the result.

To stop the app, press Ctrl + C in the terminal.

How it works

The user enters student details in the form.

Flask checks the details and passes them to the saved model.

The model predicts the final grade.

The web page displays the predicted grade out of 20.

Model results

I compared different regression models and groups of input variables. I selected Random Forest with school-accessible information available later in the course because it gave the best result in my comparison, without needing extra personal lifestyle details.
