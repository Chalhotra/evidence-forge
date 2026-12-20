"use strict";

const MAX_FILES = 4;
const MAX_FILE_BYTES = 16 * 1024;
const MAX_TOTAL_BYTES = 48 * 1024;
const exampleQuestion = "What did the Cedar Library change about its Sunday hours, and why?";
const exampleDocument = [
  "# Cedar Library pilot",
  "The Cedar Library used to close at 2 PM on Sundays.",
  "During the pilot, the Cedar Library extended Sunday hours to 5 PM.",
  "The library extended its Sunday hours because visitors requested more time to return books and use the study rooms.",
  "The library kept its weekday hours unchanged.",
].join("\n\n");

const form = document.getElementById("research-form");
const inputs = document.getElementById("inputs");
const question = document.getElementById("question");
const characterCount = document.getElementById("character-count");
const fileInput = document.getElementById("files");
const fileList = document.getElementById("file-list");
const fileDrop = document.getElementById("file-drop");
const example = document.getElementById("example");
const submit = document.getElementById("submit");
const formError = document.getElementById("form-error");
const reportPanel = document.getElementById("report-panel");
const reportStatus = document.getElementById("report-status");
const reportEmpty = document.getElementById("report-empty");
const reportLoading = document.getElementById("report-loading");
const reportBody = document.getElementById("report-body");

let selectedFiles = [];

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function showError(message = "") {
  formError.textContent = message;
  formError.hidden = !message;
}

function setQuestionCount() {
  characterCount.textContent = `${question.value.length} / ${question.maxLength}`;
}

function renderFiles() {
  fileList.replaceChildren();
  selectedFiles.forEach((file, index) => {
    const row = element("li");
    const remove = element("button", "×", "remove-file");
    remove.type = "button";
    remove.setAttribute("aria-label", `Remove ${file.name}`);
    remove.addEventListener("click", () => {
      selectedFiles.splice(index, 1);
      renderFiles();
      fileInput.focus();
    });
    row.append(
      element("span", file.name, "filename"),
      element("span", `${(file.size / 1024).toFixed(1)} KiB`, "file-size"),
      remove,
    );
    fileList.append(row);
  });
  fileList.hidden = selectedFiles.length === 0;
}

function addFiles(incoming) {
  showError();
  const additions = Array.from(incoming);
  if (additions.length === 0) return;
  const combined = [...selectedFiles, ...additions];
  if (combined.length > MAX_FILES) {
    showError(`Choose up to ${MAX_FILES} source files.`);
    return;
  }
  if (additions.some((file) => !/\.(txt|md)$/i.test(file.name))) {
    showError("Choose .txt or .md files.");
    return;
  }
  if (additions.some((file) => !file.size || file.size > MAX_FILE_BYTES)) {
    showError("Choose nonempty files of at most 16 KiB each.");
    return;
  }
  if (combined.reduce((total, file) => total + file.size, 0) > MAX_TOTAL_BYTES) {
    showError("Keep the combined file size at 48 KiB or less.");
    return;
  }
  if (new Set(combined.map((file) => file.name.toLowerCase())).size !== combined.length) {
    showError("Use a different name for each file.");
    return;
  }
  selectedFiles = combined;
  renderFiles();
}

function getReportState(result) {
  const { report, issue } = result;
  const hasEvidence = Object.keys(report.evidence).length > 0;
  if (issue && !hasEvidence) return ["Research stopped", "error"];
  if (!hasEvidence) return ["Insufficient evidence", "warning"];
  if (report.status === "partial" || issue) return ["Partial report", "warning"];
  return ["Research complete", "ok"];
}

function renderEvidence(evidence) {
  const sources = element("section", "", "sources");
  const detailsById = new Map();
  sources.append(element("h4", "Source quotes"));
  for (const [id, entry] of Object.entries(evidence)) {
    const citation = entry.citation;
    const details = element("details", "", "source-entry");
    details.append(
      element("summary", `${id} · ${citation.source_path}`),
      element("p", `Characters ${citation.start_char}–${citation.end_char}`, "source-offset"),
      element("blockquote", citation.quote),
    );
    detailsById.set(id, details);
    sources.append(details);
  }
  return { sources, detailsById };
}

function renderReport(result) {
  const { report, issue, elapsed_ms: elapsed, model_calls: calls } = result;
  const [status, tone] = getReportState(result);
  reportStatus.textContent = status;
  reportStatus.dataset.tone = tone;
  reportStatus.hidden = false;
  reportBody.replaceChildren(
    element("h3", report.question, "report-question"),
    element("p", `${(elapsed / 1000).toFixed(1)} seconds · ${calls} model ${calls === 1 ? "call" : "calls"}`, "metadata"),
  );

  const warnings = {
    provider_unavailable: "The model provider did not respond to one or more requests.",
    provider_rejected: "The model provider rejected a request.",
    invalid_model_output: "A model response could not be used.",
  };
  if (issue) {
    const explanation = Object.keys(report.evidence).length
      ? " The report shows the evidence that passed verification."
      : " Try again in a moment.";
    reportBody.append(element("p", warnings[issue] + explanation, "report-notice"));
  } else if (!report.sections.length) {
    reportBody.append(element("p", "Insufficient verified evidence.", "no-evidence"));
  }

  const { sources, detailsById } = renderEvidence(report.evidence);
  for (const section of report.sections) {
    const wrapper = element("section", "", "result-section");
    wrapper.append(element("h4", section.title));
    if (section.sentences.length === 0) {
      wrapper.append(element("p", "Insufficient verified evidence.", "no-evidence"));
    } else {
      const list = element("ul");
      for (const sentence of section.sentences) {
        const item = element("li", sentence.text);
        for (const id of sentence.evidence_ids) {
          const details = detailsById.get(id);
          if (!details) continue;
          const link = element("button", id, "citation");
          link.type = "button";
          link.setAttribute("aria-label", `Show source quote ${id}`);
          link.addEventListener("click", () => {
            details.open = true;
            details.querySelector("summary").focus({ preventScroll: true });
            details.scrollIntoView({ block: "nearest" });
          });
          item.append(" ", link);
        }
        list.append(item);
      }
      wrapper.append(list);
    }
    reportBody.append(wrapper);
  }
  if (detailsById.size) reportBody.append(sources);
  reportBody.hidden = false;
}

question.addEventListener("input", setQuestionCount);
fileInput.addEventListener("change", () => {
  addFiles(fileInput.files);
  fileInput.value = "";
});
fileDrop.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!inputs.disabled) fileDrop.classList.add("dragging");
});
fileDrop.addEventListener("dragleave", () => fileDrop.classList.remove("dragging"));
fileDrop.addEventListener("drop", (event) => {
  event.preventDefault();
  fileDrop.classList.remove("dragging");
  if (!inputs.disabled) addFiles(event.dataTransfer.files);
});
example.addEventListener("click", () => {
  question.value = exampleQuestion;
  selectedFiles = [new File([exampleDocument], "cedar-library.md", { type: "text/markdown" })];
  showError();
  setQuestionCount();
  renderFiles();
  question.focus();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  showError();
  const researchQuestion = question.value.trim();
  if (!researchQuestion || !selectedFiles.length) {
    showError("Enter a question and add at least one source document.");
    return;
  }

  inputs.disabled = true;
  example.disabled = true;
  submit.firstChild.textContent = "Running research ";
  reportStatus.hidden = true;
  reportEmpty.hidden = true;
  reportBody.hidden = true;
  reportLoading.hidden = false;
  reportPanel.setAttribute("aria-busy", "true");

  try {
    const documents = await Promise.all(selectedFiles.map(async (file) => {
      const bytes = await file.arrayBuffer();
      try {
        return { name: file.name, text: new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes) };
      } catch {
        throw new Error("Choose text files saved in UTF-8.");
      }
    }));
    const response = await fetch("/api/research", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: researchQuestion, documents }),
    });
    const result = await response.json().catch(() => null);
    if (!response.ok || !result?.report) {
      throw new Error(result?.detail || "Research is unavailable. Try again in a moment.");
    }
    renderReport(result);
    if (window.matchMedia("(max-width: 760px)").matches) {
      reportPanel.scrollIntoView({ block: "start" });
    }
  } catch (error) {
    showError(error instanceof TypeError ? "Could not reach the server. Try again." : error.message);
    reportEmpty.hidden = false;
  } finally {
    reportLoading.hidden = true;
    reportPanel.removeAttribute("aria-busy");
    submit.firstChild.textContent = "Run research ";
    example.disabled = false;
    inputs.disabled = false;
  }
});
