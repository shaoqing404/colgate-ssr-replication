"use strict";

function selectPanel(panels, field, value) {
  for (const panel of panels) {
    panel.hidden = panel.dataset[field] !== value;
  }
}

const methodPicker = document.getElementById("method-picker");
const methodPanels = document.querySelectorAll("[data-method]");
const updateMethod = () => {
  const chosen = methodPicker.querySelector("input:checked");
  selectPanel(methodPanels, "method", chosen.value);
};
methodPicker.addEventListener("change", updateMethod);
updateMethod();
methodPicker.hidden = false;

for (const field of ["profile", "survey"]) {
  const selector = document.getElementById(field);
  const panels = document.querySelectorAll(`[data-${field}]`);
  const update = () => selectPanel(panels, field, selector.value);
  selector.addEventListener("change", update);
  update();
  document.getElementById(`${field}-picker`).hidden = false;
}
