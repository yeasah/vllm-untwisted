// What an engine starts with: its configuration file and the command, to read or run by hand.

/** The file an engine was started with, as `vllm serve --config` takes it, and the command:
 * enough to start it again by hand, exactly -- the environment rides in the header. */
export function RunsAs({ config, command }: { config: string; command: string }) {
  return (
    <div className="runsas">
      <p className="quiet">config.yaml</p>
      <pre className="enginelog">{config}</pre>
      {command && <><p className="quiet">started with</p><pre className="enginelog">{command}</pre></>}
    </div>
  );
}
