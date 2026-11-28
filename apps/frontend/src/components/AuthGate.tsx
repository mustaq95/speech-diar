import { useEffect, useState, type FormEvent, type ReactNode } from "react";
import { AUTH_EXPIRED_EVENT, fetchCurrentUser, signIn } from "../adapters";
import type { AuthUser } from "../types/diarization";

type GateState = { kind: "checking" } | { kind: "signedOut" } | { kind: "signedIn"; user: AuthUser } | { kind: "unreachable"; message: string };

/** Renders `children` only while there is a valid session. Any 401 from any API
 * call (see `apiFetch`) drops back to the sign-in form. */
export function AuthGate({ children }: { children: ReactNode }) {
  const [state, setState] = useState<GateState>({ kind: "checking" });

  const check = () => {
    setState({ kind: "checking" });
    fetchCurrentUser()
      .then((user) => setState(user ? { kind: "signedIn", user } : { kind: "signedOut" }))
      .catch((error: Error) => setState({ kind: "unreachable", message: error.message }));
  };

  useEffect(() => {
    check();
    const onExpired = () => setState({ kind: "signedOut" });
    window.addEventListener(AUTH_EXPIRED_EVENT, onExpired);
    return () => window.removeEventListener(AUTH_EXPIRED_EVENT, onExpired);
  }, []);

  if (state.kind === "signedIn") return <>{children}</>;
  if (state.kind === "checking") return <div className="auth-screen" aria-busy="true" />;
  if (state.kind === "unreachable") {
    return (
      <div className="auth-screen">
        <div className="auth-card" role="alert">
          <h1>Can't reach the server</h1>
          <p className="auth-error">{state.message}</p>
          <button type="button" className="auth-submit" onClick={check}>Try again</button>
        </div>
      </div>
    );
  }
  return <SignInForm onSignedIn={(user) => setState({ kind: "signedIn", user })} />;
}

function SignInForm({ onSignedIn }: { onSignedIn: (user: AuthUser) => void }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      onSignedIn(await signIn(email, password));
    } catch (err) {
      // A network failure reaches here as a TypeError with no useful text.
      setError(err instanceof TypeError ? "Can't reach the server. Check your connection and try again." : (err as Error).message);
      setBusy(false);
    }
  };

  return (
    <div className="auth-screen">
      <form className="auth-card" onSubmit={submit}>
        <span className="brand-name">SPEECHDYN</span>
        <h1>Sign in</h1>
        <label>
          Email
          <input type="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} />
        </label>
        <label>
          Password
          <input type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} />
        </label>
        {error && <p className="auth-error" role="alert">{error}</p>}
        <button type="submit" className="auth-submit" disabled={busy}>{busy ? "Signing in…" : "Sign in"}</button>
      </form>
    </div>
  );
}
