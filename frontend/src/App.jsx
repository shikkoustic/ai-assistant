import { useState } from 'react';
import './index.css';

function App() {
  const [message, setMessage] = useState('');

  return (
    <div className="app-layout">
      <aside className="sidebar">
        <div className="sidebar-header">
          <h2>Examen</h2>
        </div>
        <div className="sidebar-content">
          <p className="sidebar-empty">No conversations yet</p>
        </div>
      </aside>
      <main className="main-content">
        <div className="chat-area">
          <div className="messages-container">
            <div className="welcome-message">
              <h1>Welcome to Examen</h1>
              <p>Your AI-powered study assistant</p>
            </div>
          </div>
          <div className="input-area">
            <input
              type="text"
              placeholder="Ask a question..."
              value={message}
              onChange={(e) => setMessage(e.target.value)}
            />
            <button>Send</button>
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
