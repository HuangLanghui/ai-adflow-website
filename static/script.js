const form = document.getElementById("generateForm");
const generateBtn = document.getElementById("generateBtn");
const statusText = document.getElementById("statusText");

const resultSection = document.getElementById("resultSection");
const analysisSection = document.getElementById("analysisSection");
const copySection = document.getElementById("copySection");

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
  statusText.textContent = "Generating campaign assets. Please wait...";
  statusText.className = "status-text";

  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      body: formData
    });

    if (!response.ok) {
      throw new Error("Generation request failed.");
    }

    const data = await response.json();

    document.getElementById("inputImage").src = data.input_url;
    document.getElementById("bannerImage").src = data.assets.banner;
    document.getElementById("posterAImage").src = data.assets.poster_a;
    document.getElementById("posterBImage").src = data.assets.poster_b;
    document.getElementById("lifestyleImage").src = data.assets.lifestyle;

    document.getElementById("dominantColor").textContent = data.analysis.dominant_color;
    document.getElementById("material").textContent = data.analysis.material;
    document.getElementById("visualStyle").textContent = data.analysis.visual_style;
    document.getElementById("lighting").textContent = data.analysis.lighting;

    document.getElementById("professionalTagline").textContent = data.copywriting.professional.tagline;
    document.getElementById("professionalBody").textContent = data.copywriting.professional.body;
    document.getElementById("professionalCta").textContent = data.copywriting.professional.cta;

    document.getElementById("emotionalTagline").textContent = data.copywriting.emotional.tagline;
    document.getElementById("emotionalBody").textContent = data.copywriting.emotional.body;
    document.getElementById("emotionalCta").textContent = data.copywriting.emotional.cta;

    document.getElementById("promotionalTagline").textContent = data.copywriting.promotional.tagline;
    document.getElementById("promotionalBody").textContent = data.copywriting.promotional.body;
    document.getElementById("promotionalCta").textContent = data.copywriting.promotional.cta;

    resultSection.classList.remove("hidden");
    analysisSection.classList.remove("hidden");
    copySection.classList.remove("hidden");

    statusText.textContent = "Campaign generated successfully.";
    statusText.className = "status-text success";

    resultSection.scrollIntoView({ behavior: "smooth" });

  } catch (error) {
    console.error(error);
    statusText.textContent = "Generation failed. Please try again.";
    statusText.className = "status-text error";
  } finally {
    generateBtn.disabled = false;
    generateBtn.textContent = "Generate Campaign";
  }
});