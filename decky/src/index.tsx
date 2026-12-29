import { callable, definePlugin } from "@decky/api";
import { ButtonItem, PanelSection, PanelSectionRow, ToggleField } from "@decky/ui";
import { useEffect, useState } from "react";
import { launchChange } from "./options";

const appId = 558260;
const install = callable<[], string>("install");
const manual = "Open the game’s Properties → General → Launch Options. Save your options before editing. With the companion installed, add or remove ./gravel-native/run before %command%.";

async function bounded<T>(task: Promise<T>, ms: number, error: string): Promise<T> {
  const timeout = Promise.withResolvers<never>();
  const timer = window.setTimeout(() => timeout.reject(new Error(error)), ms);
  try {
    return await Promise.race([task, timeout.promise]);
  } finally {
    window.clearTimeout(timer);
  }
}

async function readOptions(expected?: string) {
  const { promise, resolve } = Promise.withResolvers<string>();
  const registration = SteamClient.Apps.RegisterForAppDetails(appId, details => {
    if (typeof details?.strLaunchOptions !== "string") return;
    if (details.unAppID !== undefined && details.unAppID !== appId) return;
    const value = details.strLaunchOptions;
    if (expected === undefined || value === expected) resolve(value);
  });
  try {
    return await bounded(promise, 5000, `Steam didn’t confirm Launch Options. ${manual}`);
  } finally {
    registration.unregister();
  }
}

type Ready = { options: string; enabled: boolean; next: string };

async function changeOptions(previous?: Ready): Promise<Ready> {
  if (typeof window.SteamClient?.Apps?.SetAppLaunchOptions !== "function" ||
      typeof window.SteamClient?.Apps?.RegisterForAppDetails !== "function") {
    throw new Error(`Steam controls unavailable. ${manual}`);
  }
  let options = await readOptions();
  if (previous) {
    const changed = "Launch Options changed in Steam. Check them before trying again.";
    if (options !== previous.options) throw new Error(changed);
    if (!previous.enabled) {
      // A little longer than the 60 minutes main.py allows, so its own message arrives first.
      const error = await bounded(install(), 61 * 60000, "Installer didn’t respond. Launch Options were not changed.");
      if (error !== "") throw new Error(error || "Installation failed.");
      if (await readOptions() !== options) throw new Error(changed);
    }
    SteamClient.Apps.SetAppLaunchOptions(appId, previous.next);
    options = await readOptions(previous.next);
  }
  const change = launchChange(options);
  if (!change) throw new Error(`Custom command not recognized. ${manual}`);
  return { options, ...change };
}

// Closing and reopening Quick Access must not start a second installation, and must still say what is running.
let pending: { result: Promise<Ready>; status: string } | undefined;

function QuickAccess() {
  const [ready, setReady] = useState<Ready>();
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");

  async function refresh(previous?: Ready) {
    setError("");
    setReady(undefined);
    pending ??= {
      result: changeOptions(previous).finally(() => { pending = undefined; }),
      status: !previous ? "Reading Launch Options…" : previous.enabled ? "Disabling…"
        : "Preparing shaders, this can take several minutes. Keep the Deck awake.",
    };
    setStatus(pending.status);
    try {
      setReady(await pending.result);
    } catch (reason) {
      setError(reason instanceof Error && reason.message ? reason.message : "Couldn’t reach Decky or Steam. Try again.");
    }
  }

  useEffect(() => { void refresh(); }, []);

  return (
    <PanelSection title="Gravel">
      <PanelSectionRow>
        {ready ? (
          <ToggleField
            label="Use Gravel Native"
            description={ready.enabled
              ? "Applies on launch. Turning off keeps the installed files."
              : "Close the game first. Installs the companion and updates Launch Options for the Linux version only."}
            checked={ready.enabled}
            onChange={checked => { if (checked !== ready.enabled) void refresh(ready); }}
          />
        ) : error ? (
          <ButtonItem layout="below" description={<span role="alert">{error}</span>} onClick={() => void refresh()}>
            Check again
          </ButtonItem>
        ) : <div role="status">{status}</div>}
      </PanelSectionRow>
    </PanelSection>
  );
}

export default definePlugin(() => ({
  name: "Gravel Native",
  content: <QuickAccess />,
  icon: (
    <svg viewBox="0 0 24 24" width="1em" height="1em" fill="currentColor" aria-hidden="true">
      <path d="M3 2h2v20H3zM5 3h4v4H5zm8 0h4v4h-4zM9 7h4v4H9zm8 0h4v4h-4zM5 11h4v4H5zm8 0h4v4h-4z" />
    </svg>
  ),
}));
