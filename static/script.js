const form = document.getElementById("generateForm");
const generateBtn = document.getElementById("generateBtn");
const statusText = document.getElementById("statusText");

const resultSection = document.getElementById("resultSection");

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
  statusText.textContent = "Running Project1 AI-AdFlow pipeline. This may take a few minutes...";
  statusText.className = "status-text";

  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      body: formData
    });

    const data = await response.json();

    if (!response.ok) {
      console.error(data);
      throw new Error(data.error || "Generation failed.");
    }

    document.getElementById("inputImage").src = data.input_url;

    if (data.assets.banner) {
      document.getElementById("bannerImage").src = data.assets.banner;
    }

    if (data.assets.poster_a) {
      document.getElementById("posterAImage").src = data.assets.poster_a;
    }

    if (data.assets.poster_b) {
      document.getElementById("posterBImage").src = data.assets.poster_b;
    }

    if (data.assets.lifestyle) {
      document.getElementById("lifestyleImage").src = data.assets.lifestyle;
    }

    const videoElement = document.getElementById("adVideo");
    if (videoElement && data.assets.ad_video) {
      videoElement.src = data.assets.ad_video;
      videoElement.load();
    }

    resultSection.classList.remove("hidden");

    statusText.textContent = "Project1 campaign generated successfully.";
    statusText.className = "status-text success";

    resultSection.scrollIntoView({ behavior: "smooth" });

  } catch (error) {
    console.error(error);
    statusText.textContent = "Generation failed: " + error.message;
    statusText.className = "status-text error";
  } finally {
    generateBtn.disabled = false;
    generateBtn.textContent = "Generate Campaign";
  }
});