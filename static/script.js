function predict() {
    document.getElementById("loading").style.display = "block";

    const data = {
        fever: document.getElementById("fever").value,
        headache: document.getElementById("headache").value,
        cough: document.getElementById("cough").value,
        fatigue: document.getElementById("fatigue").value,
        vomiting: document.getElementById("vomiting").value
    };

    fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        })
        .then(response => response.json())
        .then(result => {
            document.getElementById("loading").style.display = "none";
            document.getElementById("result").style.display = "block";
            document.getElementById("disease-result").innerText = result.disease;

            // Set download link
            document.getElementById("download-link").href = "/download_report/" + result.prediction_id;
        });
}