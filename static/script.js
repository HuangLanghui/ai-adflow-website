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

async function readResponseSafely(response) {
  const text = await response.text();

  try {
    return {
      isJson: true,
      data: JSON.parse(text),
      raw: text
    };
  } catch (error) {
    return {
      isJson: false,
      data: null,
      raw: text
    };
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

    const parsed = await readResponseSafely(response);

    if (!response.ok) {
      let errorMessage = "";

      if (parsed.isJson && parsed.data) {
        errorMessage += parsed.data.error || "Generation failed.";

        if (parsed.data.detail) {
          errorMessage += "\n\nDetail:\n" + parsed.data.detail;
        }

        if (parsed.data.stderr) {
          errorMessage += "\n\nstderr:\n" + parsed.data.stderr;
        }

        if (parsed.data.stdout) {
          errorMessage += "\n\nstdout:\n" + parsed.data.stdout;
        }
      } else {
        errorMessage += "The server returned a non-JSON error page.\n\n";
        errorMessage += "This usually means the backend crashed, timed out, or Render returned an HTML error page.\n\n";
        errorMessage += "Raw server response:\n\n";
        errorMessage += parsed.raw.slice(0, 3000);
      }

      throw new Error(errorMessage);
    }

    if (!parsed.isJson) {
      throw new Error(
        "Expected JSON, but the server returned HTML/text:\n\n" +
        parsed.raw.slice(0, 3000)
      );
    }

    const data = parsed.data;

    setImage("inputImage", data.input_url);
    setImage("bannerImage", data.assets?.banner);
    setImage("posterAImage", data.assets?.poster_a);
    setImage("posterBImage", data.assets?.poster_b);
    setImage("lifestyleImage", data.assets?.lifestyle);

    setVideo("adVideo", data.assets?.ad_video || data.assets?.raw_video);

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