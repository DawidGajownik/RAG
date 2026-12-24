
function render(messages) {
    const chat = document.getElementById("chat");
    chat.innerHTML = "";

    for (const item of messages) {
        if (!item.text || !item.text.trim()) continue;

        const div = document.createElement("div");
        div.className = "msg " + item.role;
        div.innerText = item.text;

        chat.appendChild(div);
    }

    chat.scrollTop = chat.scrollHeight;
}

function createMessage(className) {
    const div = document.createElement("div");
    div.className = "msg " + className;
    div.style.display = "none";

    document.getElementById("chat").appendChild(div);

    return div;
}

function appendText(div, text) {
    if (!text) return;

    div.innerText += text;

    if (div.innerText.trim().length > 0) {
        div.style.display = "block";
    }

    const chat = document.getElementById("chat");
    chat.scrollTop = chat.scrollHeight;
}

async function send() {
    const q = document.getElementById("q");
    const button = document.getElementById("send-button");

    const text = q.value.trim();

    if (!text || button.disabled) return;

    q.value = "";
    button.disabled = true;

    try {
        // Dodanie pytania do historii
        const resQ = await fetch("/question", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ text })
        });

        if (!resQ.ok) {
            throw new Error("Błąd podczas wysyłania pytania");
        }

        const dataQ = await resQ.json();
        render(dataQ.messages);

        // Przygotowanie okienek odpowiedzi
        const thinkDiv = createMessage("think");
        const answerDiv = createMessage("Assistant");

        // Rozpoczęcie streamingu
        const resA = await fetch("/answer", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ text })
        });

        if (!resA.ok) {
            throw new Error("Błąd podczas generowania odpowiedzi");
        }

        if (!resA.body) {
            throw new Error("Przeglądarka nie obsługuje streamingu");
        }

        const reader = resA.body.getReader();
        const decoder = new TextDecoder();

        let buffer = "";

        while (true) {
            const { value, done } = await reader.read();

            if (done) break;

            buffer += decoder.decode(value, { stream: true });

            const lines = buffer.split("\n");
            buffer = lines.pop();

            for (const line of lines) {
                if (!line.trim()) continue;

                const data = JSON.parse(line);

                if (data.type === "think") {
                    appendText(thinkDiv, data.content);
                }

                if (data.type === "answer") {
                    thinkDiv.style.display = "none";
                    thinkDiv.innerText = "";

                    appendText(answerDiv, data.content);
}
            }
        }

        // Obsługa ostatniego fragmentu bez znaku nowej linii
        buffer += decoder.decode();

        if (buffer.trim()) {
            const data = JSON.parse(buffer);

            if (data.type === "think") {
                appendText(thinkDiv, data.content);
            }

            if (data.type === "answer") {
                thinkDiv.style.display = "none";
                thinkDiv.innerText = "";

                appendText(answerDiv, data.content);
            }
        }

    } catch (error) {
        console.error("Chat error:", error);
        const errorDiv = createMessage("Assistant");
        appendText(errorDiv, "Wystąpił błąd: " + error.message);

    } finally {
        button.disabled = false;
        q.focus();
    }
}

// Pobranie historii przy uruchomieniu strony
async function loadMessages() {
    try {
        const res = await fetch("/messages");

        if (!res.ok) {
            throw new Error("Nie udało się pobrać historii");
        }

        const data = await res.json();
        render(data.messages);

    } catch (error) {
        console.error("Loading messages error:", error);
    }
}

loadMessages();
