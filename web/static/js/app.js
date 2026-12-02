// Teny web shell. Chat behavior will be added after the model API exists.
document.addEventListener("DOMContentLoaded", () => {
  const composer = document.getElementById("composer");
  if (composer) composer.addEventListener("submit", (event) => event.preventDefault());
});
