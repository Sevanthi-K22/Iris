
const form = document.getElementById("predictionForm");
const predictBtn = document.getElementById("predictBtn");
const resetBtn = document.getElementById("resetBtn");

const resultDiv = document.getElementById("result");
const predictionText = document.getElementById("prediction");
const probabilitiesDiv = document.getElementById("probabilities");
const errorText = document.getElementById("error");

const fields = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
];

// Fill the form using sample measurements.
document.querySelectorAll(".sample-btn").forEach(button => {
    button.addEventListener("click", () => {
        const values = button.dataset.values.split(",");

        fields.forEach((field, index) => {
            document.getElementById(field).value = values[index];
        });

        errorText.textContent = "";
        resultDiv.classList.add("hidden");
    });
});

// Predict flower species.
form.addEventListener("submit", async function (event) {
    event.preventDefault();

    resultDiv.classList.add("hidden");
    errorText.textContent = "";
    probabilitiesDiv.innerHTML = "";

    const inputData = {};

    for (const field of fields) {
        const value = Number(document.getElementById(field).value);

        if (!Number.isFinite(value) || value <= 0) {
            errorText.textContent =
                "Please enter valid positive measurements.";
            return;
        }

        inputData[field] = value;
    }

    predictBtn.disabled = true;
    predictBtn.innerHTML = "Analyzing...";

    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(inputData)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed.");
        }

        predictionText.textContent = data.prediction;

        if (data.probabilities) {
            for (const [species, probability] of
                Object.entries(data.probabilities)) {

                const safeProbability = Math.max(
                    0,
                    Math.min(100, Number(probability))
                );

                const item = document.createElement("div");
                item.className = "probability-item";

                const label = document.createElement("div");
                label.className = "probability-label";

                const name = document.createElement("span");
                name.textContent = species;

                const percentage = document.createElement("span");
                percentage.textContent = `${safeProbability}%`;

                label.append(name, percentage);

                const bar = document.createElement("div");
                bar.className = "progress-bar";

                const fill = document.createElement("div");
                fill.className = "progress-fill";
                fill.style.width = `${safeProbability}%`;

                bar.appendChild(fill);
                item.append(label, bar);
                probabilitiesDiv.appendChild(item);
            }
        } else {
            probabilitiesDiv.textContent =
                "Prediction probabilities are unavailable for this model.";
        }

        resultDiv.classList.remove("hidden");

        resultDiv.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    } catch (error) {
        errorText.textContent = error.message;
    } finally {
        predictBtn.disabled = false;
        predictBtn.innerHTML = 'Predict Species <span>&#8594;</span>';
    }
});

// Reset the form and previous prediction.
form.addEventListener("reset", () => {
    resultDiv.classList.add("hidden");
    errorText.textContent = "";
    probabilitiesDiv.innerHTML = "";
});
