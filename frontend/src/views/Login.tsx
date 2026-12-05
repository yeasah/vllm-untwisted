// The login, when the manager asks for one (`api/access.py`). With no account yet, there is
// nobody to log in as: the first is made with the CLI, on the box, by whoever runs it.
import { useState } from "react";
import { api, type User } from "../api/client";

export function Login({ accounts, onIn }: { accounts: boolean; onIn: (user: User) => void }) {
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  if (!accounts) {
    return (
      <div className="login card">
        <h2>untwisted</h2>
        <p>There is no account yet. On the machine the manager runs on:</p>
        <pre className="mono">untwisted user add NAME</pre>
        <p className="quiet">then reload this page and log in.</p>
      </div>
    );
  }
  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      onIn((await api.login(name, password)).user);
    } catch (x) {
      setError((x as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <form className="login card" onSubmit={submit}>
      <h2>untwisted</h2>
      <label>Account<input autoFocus autoComplete="username" value={name} onChange={(e) => setName(e.target.value)} /></label>
      <label>Password<input type="password" autoComplete="current-password" value={password}
                            onChange={(e) => setPassword(e.target.value)} /></label>
      <button className="primary" type="submit" disabled={busy || !name || !password}>
        {busy && <span className="spinner" aria-hidden />}Log in</button>
      {error && <p className="error">{error}</p>}
    </form>
  );
}
