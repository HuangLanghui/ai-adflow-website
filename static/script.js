async function generateCampaign() {
  const productName = document.getElementById("productName").value;
  const imageInput = document.getElementById("imageInput");
  const status = document.getElementById("status");

  if (!imageInput.files[0]) {
    alert("Please upload a product image.");
    return;
  }

  status.innerText = "Generating AI-AdFlow campaign...";

  const formData = new FormData();
  formData.append("product_name", productName);
  formData.append("image", imageInput.files[0]);

  const response = await fetch("/api/generate", {
    method: "POST",
    body: formData
  });

  const data = await response.json();

  if (data.error) {
    status.innerText = data.error;
    return;
  }

  document.getElementById("analysisSection").classList.remove("hidden");
  document.getElementById("copySection").classList.remove("hidden");
  document.getElementById("assetsSection").classList.remove("hidden");
  document.getElementById("mediaSection").classList.remove("hidden");

  document.getElementById("analysisBox").innerText =
    JSON.stringify(data.analysis, null, 2);

  document.getElementById("professionalCopy").innerText =
    data.copywriting.professional.tagline + "\n\n" +
    data.copywriting.professional.body + "\n\n" +
    data.copywriting.professional.cta;

  document.getElementById("emotionalCopy").innerText =
    data.copywriting.emotional.tagline + "\n\n" +
    data.copywriting.emotional.body + "\n\n" +
    data.copywriting.emotional.cta;

  document.getElementById("promotionalCopy").innerText =
    data.copywriting.promotional.tagline + "\n\n" +
    data.copywriting.promotional.body + "\n\n" +
    data.copywriting.promotional.cta;

  document.getElementById("posterA").src = data.assets.poster_a;
  document.getElementById("posterB").src = data.assets.poster_b;
  document.getElementById("banner").src = data.assets.banner;
  document.getElementById("lifestyle").src = data.assets.lifestyle;

  document.getElementById("videoStatus").innerText =
    data.video.status + "\n" + data.video.description;

  document.getElementById("audioStatus").innerText =
    data.audio.status + "\n" + data.audio.description;

  status.innerText = "Campaign generated successfully.";
}