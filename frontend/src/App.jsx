import { useState, useRef, useEffect } from 'react';
import './index.css';

const API_BASE = 'http://127.0.0.1:8000';

function App() {
  const [message, setMessage] = useState('');
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const messagesEnd = useRef(null);

  useEffect(() => {
    messagesEnd.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const sendMessage = async () => {
    if (!message.trim() || loading) return;
    const userMsg = { role: 'user', content: message };
    setMessages(prev => [...prev, userMsg]);
    setMessage('');
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: message, session_id: 'default' }),
      });
      const data = await res.json();
      setMessages(prev => [...prev, { role: 'assistant', content: data.response || 'No response.' }]);
    } catch (err) {
      setMessages(prev => [...prev, { role: 'assistant', content: 'Error: could not reach the server.' }]);
    }
    setLoading(false);
  };

  return (
    <div className="app-layout">
      <aside className={`sidebar ${sidebarOpen ? 'open' : 'closed'}`}>
        <div className="sidebar-header">
          <h2>Examen</h2>
          <button onClick={() => setSidebarOpen(!sidebarOpen)}>☰</button>
        </div>
        <div className="sidebar-content">
          <p className="sidebar-empty">No conversations yet</p>
        </div>
      </aside>
      <main className="main-content">
        <div className="chat-area">
          <div className="messages-container">
            {messages.length === 0 && (
              <div className="welcome-message">
                <h1>Welcome to Examen</h1>
                <p>Your AI-powered study assistant. Upload a PDF and start asking questions.</p>
              </div>
            )}
            {messages.map((m, i) => (
              <div key={i} className={`message ${m.role}`}>
                <div className="message-content">{m.content}</div>
              </div>
            ))}
            {loading && <div className="message assistant"><div className="message-content typing">Thinking...</div></div>}
            <div ref={messagesEnd} />
          </div>
          <div className="input-area">
            <input
              type="text"
              placeholder="Ask a question about your study material..."
              value={message}
              onChange={(e) => setMessage(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && sendMessage()}
              disabled={loading}
            />
            <button onClick={sendMessage} disabled={loading || !message.trim()}>Send</button>
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
