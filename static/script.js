const form = document.getElementById("generateForm");
const generateBtn = document.getElementById("generateBtn");
const statusText = document.getElementById("statusText");

const resultSection = document.getElementById("resultSection");
const debugSection = document.getElementById("debugSection");
const debugText = document.getElementById("debugText");

function setImage(id, src) {
  const element = document.getElementById(id);
  if (!element) return;

  const card = element.closest(".result-card");

  if (src) {
    element.src = src;
    if (card) card.style.display = "block";
  } else {
    if (card) card.style.display = "none";
  }
}

function setVideo(id, src) {
  const element = document.getElementById(id);
  if (!element) return;

  const card = element.closest(".result-card");

  if (src) {
    element.src = src;
    element.load();
    if (card) card.style.display = "block";
  } else {
    if (card) card.style.display = "none";
  }
}

form.addEventListener("submit", async function (event) {
  event.preventDefault();

  const productName = document.getElementById("productName").value;
  const productImage = document.getElementById("productImage").files[0];

  if (!productImage) {
    statusText.textContent = "Please upload a product image first.";
    statusText.className = "status-text error";
    return;
  }

  const formData = new FormData();
  formData.append("image", productImage);
  formData.append("product_name", productName);

  generateBtn.disabled = true;
  generateBtn.textContent = "Generating...";
  statusText.textContent = "Running Project1 AI-AdFlow pipeline. This may take several minutes...";
  statusText.className = "status-text";

  debugSection.classList.add("hidden");
  debugText.textContent = "";

  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      body: formData
    });

    const data = await response.json();

    if (!response.ok) {
      console.error("Generation error:", data);

      let detailMessage = data.error || "Generation failed.";

      if (data.detail) {
        detailMessage += "\n\nDetail:\n" + data.detail;
      }

      if (data.stderr) {
        detailMessage += "\n\nstderr:\n" + data.stderr;
      }

      if (data.stdout) {
        detailMessage += "\n\nstdout:\n" + data.stdout;
      }

      throw new Error(detailMessage);
    }

    setImage("inputImage", data.input_url);
    setImage("bannerImage", data.assets.banner);
    setImage("posterAImage", data.assets.poster_a);
    setImage("posterBImage", data.assets.poster_b);
    setImage("lifestyleImage", data.assets.lifestyle);

    setVideo("adVideo", data.assets.ad_video || data.assets.raw_video);

    resultSection.classList.remove("hidden");

    statusText.textContent = "Project1 campaign generated successfully.";
    statusText.className = "status-text success";

    resultSection.scrollIntoView({ behavior: "smooth" });

  } catch (error) {
    console.error(error);

    statusText.textContent = "Generation failed. See debug information below.";
    statusText.className = "status-text error";

    debugText.textContent = error.message;
    debugSection.classList.remove("hidden");
    debugSection.scrollIntoView({ behavior: "smooth" });

  } finally {
    generateBtn.disabled = false;
    generateBtn.textContent = "Generate Campaign";
  }
});