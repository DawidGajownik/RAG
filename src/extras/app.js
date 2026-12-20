function render(messages) {
  const chat = document.getElementById("chat");
  chat.innerHTML = "";
  for (const item of messages) {
    const div = document.createElement("div");
    div.className = "msg " + item.role;
    div.innerText = item.text;
    chat.appendChild(div);
  }
  chat.scrollTop = chat.scrollHeight;
}

async function send() {
  const q = document.getElementById("q");
  const text = q.value.trim();
  if (!text) return;
  q.value = "";

  const resQ = await fetch("/question", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });
  const dataQ = await resQ.json();
  render(dataQ.messages);

  const resA = await fetch("/answer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });
  const dataA = await resA.json();
  render(dataA.messages);
}

fetch("/messages").then(r => r.json()).then(data => render(data.messages));
