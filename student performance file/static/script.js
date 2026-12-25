const form = document.getElementById("predictionForm");
const button = document.getElementById("predictButton");
const resultCard = document.getElementById("resultCard");
const errorMessage = document.getElementById("errorMessage");

const numericFields = [
    "age", "traveltime", "studytime", "failures", "absences", "G1", "G2"
];

const allFields = [
    "school", "sex", "age", "address", "traveltime", "studytime",
    "failures", "schoolsup", "paid", "activities", "higher", "internet",
    "absences", "G1", "G2"
];

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    errorMessage.textContent = "";
    resultCard.classList.add("hidden");
    button.disabled = true;
    button.textContent = "Predicting...";

    const studentData = {};

    allFields.forEach((field) => {
        const value = document.getElementById(field).value;
        studentData[field] = numericFields.includes(field) ? Number(value) : value;
    });

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(studentData)
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Prediction failed.");
        }

        document.getElementById("predictedGrade").textContent =
            result.predicted_grade.toFixed(1);
        document.getElementById("resultMessage").textContent = result.message;

        const percentage = (result.predicted_grade / 20) * 100;
        const gradeFill = document.getElementById("gradeFill");
        gradeFill.style.width = `${percentage}%`;
        gradeFill.className = result.level;

        resultCard.classList.remove("hidden");
        resultCard.scrollIntoView({behavior: "smooth", block: "center"});
    } catch (error) {
        errorMessage.textContent = error.message;
    } finally {
        button.disabled = false;
        button.textContent = "Predict Final Grade";
    }
});
