# OwlBank infra (AWS CDK, Python)

The AWS side of the OwlBank inbound voice blueprint. It is a separate uv project, so the application's dependencies and the CDK's stay apart.

Synth and the tests run offline: no AWS credentials, no lookups, no deploy. The account is a fake default (`111111111111`) unless `accountId` is set. You don't need a system Node.js or the npm CDK CLI: the `nodejs-wheel-binaries` dependency provides `node` for jsii inside the venv, pinned below 25 to a release jsii supports, and it is used even when another `node` is on `PATH` (`owlbank_infra/node_bootstrap.py`). The npm CDK CLI (`npx aws-cdk@2`, for deploys) runs on the system Node.

## Conventions

- **Paths.** `repo` is the repository root and `infra` is `infra/`. Each command says which one it runs from.
- **Credentials.** Commands use the AWS credentials in your environment. Export `AWS_PROFILE=<profile>` (and `AWS_DEFAULT_REGION` if the profile has none) in every shell you use for these steps: `populate_secrets`, `check_secrets`, `twilio_setup`, `seed`, `masking`, `web_activity` and the other scripts have no `--profile` flag, and the first-deploy `cdk` and `aws` commands carry none, so they read the environment. `preflight.py`, `check_resolver.py`, `call_timeline.py` and `push_bridge_image.py` also take `--profile`; the examples show it, and with `AWS_PROFILE` exported you can leave it out. Temporary credentials expire, and a long deploy can outlast them: when a command reports expired credentials, renew them the way your organization does.
- **Context flags are not remembered.** The CDK keeps no `-c key=value` between runs, and an omitted key goes back to its default. Pass your full flag set on **every** deploy of every stack that reads it, including a stack deployed as a dependency (a stack is deployed alone only with `--exclusively`), and run `cdk diff` first. In zsh, write the flags inline or in an array: a variable holding flags reaches the CDK as one argument and the context is lost. This is "the context rule" in the rest of this file. The `twilioPhoneNumber` flag is part of it: pass it on every deploy that includes `OwlBankBridge`, directly or as a dependency.
- **Reseeds.** `scripts/seed.py` keeps some live settings and overwrites others; the rules are in the "What a reseed keeps" paragraph under "Deploying a change".
- **Terms.** *TAC* is Twilio Agent Connect, the library the bridge uses to talk to Twilio. *CMK* is the customer-managed KMS key `alias/owlbank-data` that `OwlBankData` creates. *Orchestrator* is Twilio Conversation Orchestrator, which holds the conversation, and *Memory* is its profile store. *Conversation Relay* streams the call's speech as text to the bridge. The *AgentCore harness* is AgentCore's managed agent loop, which this solution does not use (see the production guide, "Why not the AgentCore harness?"). *Phase pre* and *phase post* are `scripts/twilio_setup.py --phase pre` (Twilio setup that needs no domain, run before the stacks) and `--phase post` (the webhooks, run after the stacks).

## Commands

```bash
cd infra
uv sync
uv run python app.py
uv run pytest -q
```

`uv sync` runs once. `app.py` synthesizes all stacks to `cdk.out/` (cdk-nag runs here). `pytest` covers synth, policy assertions, cdk-nag and schema parity.

The deploy helpers in `infra/scripts/` are `preflight.py`, `push_bridge_image.py`, `build_lambda_deps.py` and `resolve_models.py`; the operator scripts in `scripts/` (repository root) are `seed.py`, `populate_secrets.py`, `check_secrets.py`, `twilio_setup.py`, `deploy_flex_plugin.py`, `assign_agent_skills.py`, `prompt_suite.py`, `check_resolver.py`, `hash_tool.py`, `masking.py`, `call_timeline.py`, `memory_history.py`, `web_activity.py` and `rehearse_human_leg.py`.

`app.py` reads its context from `cdk.json` and `-c` flags. Tests pass context to `owlbank_infra.app_builder.build_app(context)` directly.

## Two exposure modes

Chosen by whether `domainName` is set.

| | CloudFront mode (no `domainName`; the default, for dev and test) | Custom-domain mode (`domainName` + `certificateArn`; the production recommendation) |
|---|---|---|
| Bridge WebSocket | CloudFront distribution on `d....cloudfront.net` (default certificate), CLOUDFRONT-scope WAF, a **VPC origin** to an **internal** ALB in the private subnets | Public ALB in the public subnets, HTTPS listener (ACM, TLS 1.3 policy), regional WAF |
| ALB listener and security group | HTTP 80 only. Ingress: port 80 from the CloudFront origin-facing managed prefix list, nothing else. No `0.0.0.0/0` anywhere in ingress. **Second control:** the VPC origin sends a secret header `X-Origin-Verify`, and the listener's default action is a fixed **403**; one rule at priority 1 forwards only when the header matches. The prefix list alone admits every CloudFront distribution in every account; the header is what ties the ALB to this deployment's distribution | HTTPS 443 from `0.0.0.0/0` (Twilio's IPs are dynamic) |
| CloudFront to ALB hop | **HTTP** (the ALB has no certificate). **Unencrypted**, for dev and test only (see "The unencrypted hops" below) | n/a (TLS at the ALB) |
| API Gateway | default `execute-api` endpoint **on**, with regional WAF, stage throttling, Basic auth and the signature check | `voice.<domain>`, `execute-api` **off** |
| Region | `us-east-1` only (CloudFront WAF lives there); synth fails otherwise | any |
| Outputs | `RelayDomain` (the CloudFront domain), `ApiDomain` (the execute-api host), `ApiStage` | `RelayDomain`, `AlbDnsName`, `ApiDomain`, `ApiDomainTarget` |

The bridge learns its public host from the container variable `TWILIO_VOICE_PUBLIC_DOMAIN` (TAC's own setting, see "Terms"; a plain variable, not a secret), set from the distribution domain or from `relay.<domain>`. It pins `X-Forwarded-Host` to it and checks the WebSocket signature against `wss://<that host>/ws`.

### The origin-verify header

A secret `owlbank/<stage>/bridge/origin-verify` (Bridge stack, the CMK, generated by Secrets Manager: 48 characters, no punctuation, never in a template, not populated by a script) feeds two places through the same `{{resolve:secretsmanager:<arn>:SecretString:::}}` dynamic reference: the distribution's origin custom header `X-Origin-Verify`, and the ALB listener rule's `http-header` condition. CloudFormation resolves it when it creates or updates those resources. **Check on the first deploy** that the header resolves and the ALB forwards: a request through the distribution succeeds, while the listener's default action answers 403 to any request without the header. The ALB's own health checks go from the load balancer to the targets and never pass through listener rules, so the target group's `/health` check is unaffected. Rotation and its trade-offs are in the [production guide](../docs/production-guide.md) (section 3): rotate by writing a new secret version and redeploying with `originVerifySecretVersion=<VersionId>`.

### The unencrypted hops (CloudFront mode)

The CloudFront mode, meant for **dev and test only**, uses plain HTTP on one hop: **CloudFront to the ALB (port 80)**. That is acceptable there because it stays inside AWS's network and the private subnets, the ALB is internal and gated by the origin-facing prefix list plus the secret origin header, and call tokens travel KMS-sealed, never in the clear on this hop (the traffic is call text and prompts). It is an exception to the encrypt-in-transit rule.

**Production requires** the custom-domain mode (`domainName` + `certificateArn`) with HTTPS to the ALB. `stage=prod` without `domainName` **fails synth** with an error that says so. On Fargate, in every exposure mode, the ALB talks HTTPS to the task on 8080 with a self-signed certificate the task makes in memory at start-up. The ALB does not validate target certificates, so this encrypts the hop but does not authenticate the task. On AgentCore hosting the Runtime fronts the container over HTTP, unchanged.

## Two bridge hostings (`bridgeHosting`)

`bridgeHosting=fargate` (the default) is everything above. `bridgeHosting=agentcore` runs the **same bridge image** (`src/tac_bridge/Dockerfile`, arm64, the same Strands loop) as an AgentCore Runtime. AgentCore Runtime is only a host here; it is not the AgentCore harness (see "Terms" above). When to choose each: production guide, "Hosting options for the bridge". **Fargate is the default** (WAF and the Twilio signature on the WebSocket); `agentcore` is opt-in, for example for lower-cost low-volume testing.

| | `fargate` (default) | `agentcore` |
|---|---|---|
| Where the bridge runs | ECS Fargate tasks behind the ALB (either exposure mode above) | `AWS::BedrockAgentCore::Runtime` `owlbank_<stage>_bridge`, DEFAULT endpoint only; one microVM per call, session ID = the CallSid |
| WebSocket URL in the TwiML (Twilio's XML call instructions) | `wss://<relay host>/ws?n=<nonce>`; the bridge checks the Twilio signature, then the nonce | A SigV4 pre-signed `wss://bedrock-agentcore.<region>.amazonaws.com/runtimes/<encoded Runtime ARN>/ws?...` minted by the front door for each connect, valid at most 300 s, signed with credentials of the role `owlbank-<stage>-relay-presign`. The nonce travels as `<Parameter name="n">`, because AgentCore forwards no query parameters to the container. The bridge checks the binding (the Runtime session-ID header, `setup.callSid` and `customParameters.callSid` are equal, and the process is pinned to its first session), then the nonce |
| Exposure | CloudFront or a public ALB, both with WAF | The AWS-owned AgentCore endpoint, IAM (SigV4) only; no WAF in front |
| Image | Built by `cdk deploy` (Finch, `CDK_DOCKER=finch`) | Pushed to `OwlBankBridgeImage`'s ECR repository by `infra/scripts/push_bridge_image.py`, referenced by digest (`-c bridgeImageDigest=sha256:...`) |
| Start of a call | n/a | The front door invokes `runtime_warmer` (Event) on a new call's `incoming`; it calls `InvokeAgentRuntime` with `{"action": "prewarm"}` on the call's session, so the microVM boots during the IVR |
| End of a call | The task keeps running | `/voice/status` calls `StopRuntimeSession` once per call; if that fails, the idle timeout (`agentcoreIdleTimeoutSeconds`) stops the session |
| 60-minute WebSocket cap | n/a | AgentCore closes the socket at about 60 min 57 s; `connect-action` reconnects silently (`relay_reconnect reason=stream_limit`), at most 4 times per call |
| Orchestrator status callback (`twilio_setup.py --phase post`) | `https://<RelayDomain>/webhook` on the bridge | `https://<user>:<password>@<api>/voice/orchestrator` on the front door: acknowledged and logged, not forwarded |
| Network | `OwlBankNetwork` (VPC, NAT, flow logs) | `agentcoreNetworkMode=vpc` (default): the private subnets whose AZ ID AgentCore supports, and a security group with egress on TCP 443 only and no ingress. `public`: no VPC, and `OwlBankNetwork` is not in the app |
| Bridge logs | `/owlbank/ecs/tac-bridge` | `/aws/bedrock-agentcore/runtimes/<RuntimeId>-DEFAULT`, created by the stack with the CMK and the stage's retention (`RuntimeLogGroup` output); the warmer logs to `/owlbank/lambda/runtime_warmer` |
| Bridge to Compute | SSM String parameter `/owlbank/<stage>/bridge/relay` = the relay host | The same parameter = the Runtime ARN |

Also in `agentcore`: `reuseConversation=true` is required (synth fails otherwise, naming both keys: without Orchestrator's `CLOSED` event a re-entry on a new conversation finds a stale session). The Runtime has no customer-managed key (CloudFormation has no key property on it; AgentCore encrypts its data with AWS-owned keys); its log group and the ECR repository use the CMK. The Fargate resources that are `RETAIN` with a fixed name stay in the Bridge template, dormant: the origin-verify secret (CloudFront mode) and, at `stage=prod`, `/owlbank/ecs/tac-bridge` and the bridge's `aws-waf-logs-owlbank-prod-*` group.

## Stacks

Stack order: Data, Network, Agent, BridgeImage, Bridge, Compute, Api, then the optional Admin.

| Stack | Purpose |
|---|---|
| `OwlBankData` | Encryption keys, DynamoDB tables, secrets, alarm topic, Access Analyzer. |
| `OwlBankNetwork` | The VPC for the bridge (Fargate, or the AgentCore Runtime in VPC mode). |
| `OwlBankAgent` | AgentCore Memory and Gateway. |
| `OwlBankBridgeImage` | The ECR repository for the bridge image. |
| `OwlBankBridge` | The bridge: ECS Fargate behind the ALB, or an AgentCore Runtime. |
| `OwlBankCompute` | The Lambdas: front door, auth service, tools, Context API, Flex authorizer. |
| `OwlBankApi` | The REST API for Twilio's webhooks and the Flex Context API. |
| `OwlBankAdmin` | Optional admin console (`adminConsole`). |

**OwlBankData**

- The CMK (`alias/owlbank-data`, rotation on) for DynamoDB, Secrets Manager, logs, the alarm topic and AgentCore; its CloudWatch Logs statement covers only `/owlbank/*` and `aws-waf-logs-owlbank-*`.
- The token-sealing key (`alias/owlbank-token-sealing`), whose key policy lets only the front door role (encrypt, decrypt), the auth service role (encrypt: it seals the prepared welcome) and the bridge task role (decrypt) use it, with a `call_sid` encryption context, and denies crypto to every other principal; the account root keeps key administration only.
- The alarm topic `owlbank-<stage>-alarms` (CMK, TLS only).
- An IAM Access Analyzer (`owlbank-<stage>-account`, type ACCOUNT).
- An EventBridge rule on the default bus, `owlbank-<stage>-bedrock-logging-change`, that sends CloudTrail's `PutModelInvocationLoggingConfiguration` (this Region only) to the alarm topic; the topic and key policies admit EventBridge only with that rule as the source (production guide, "Bedrock model-invocation logging").
- DynamoDB tables with the key schemas from `owlbank.store.SCHEMAS`, PITR (point-in-time recovery) on, and TTL `expires_at` on tokens, calls and segments.
- The `bridgestops` table (fixed name `owlbank-<stage>-bridgestops`, either hosting): one record per bridge task that ECS has decided to stop (partition key `task_id`, plus `stopping_at`, `stop_code` and `expires_at`). On demand, the CMK, TTL `expires_at` (two hours), no index, no stream, no PITR, retained and deletion-protected at `prod` like the other tables. It is not in `owlbank.store.SCHEMAS` and gets no variable on the Lambdas: only the stop marker writes it and the bridge task reads its own record. With `bridgeHosting=fargate` the CMK's policy also lets EventBridge encrypt into the stop marker's dead-letter queue, for that one rule only. **Deploy `OwlBankData` before `OwlBankBridge` for this change**: the Bridge stack names the table by its fixed name, and a task whose table doesn't exist yet logs `stop_watch_unavailable` (`error_class` `ResourceNotFoundException`) on every read and hands calls over only at SIGTERM.
- Secrets: `owlbank/twilio/api-key` and `owlbank/twilio/auth-token` (placeholders you fill in), `owlbank/twilio/basic-auth` (generated), and `owlbank/twilio/context-api-key` (when `contextApiRestrictedKey=on`).

**OwlBankNetwork**

- A VPC across 2 explicit AZs (`<region>a` and `b`, or `availabilityZones`), with public subnets (ALB, NAT) and private subnets (Fargate, or the Runtime in `agentcore` VPC mode), NAT gateways (`natGateways`, default 1), REJECT flow logs (`/owlbank/vpc/flow-logs`) and a DynamoDB gateway endpoint on the private route tables.
- Not in the app with `bridgeHosting=agentcore` + `agentcoreNetworkMode=public`.

**OwlBankAgent**

- `CfnMemory` with no strategies, a 3-day expiry and the CMK.
- `CfnGateway` (IAM inbound, MCP, CMK); its `level0_tools` Lambda target is added by `OwlBankCompute`.
- Its outputs `GatewayUrl` and `MemoryId` go to the bridge, whose Strands agent loop uses both.
- There is no agent runtime in this stack: the agent loop runs in the bridge.

**OwlBankBridgeImage**

- The bridge image's ECR repository `owlbank-<stage>-bridge` (immutable tags, scan on push, the CMK by its alias, `RETAIN`).
- In the app on both hostings.
- It follows Data for deploy order only, and with `agentcore` the Bridge stack follows it.

**OwlBankBridge**

- ECS Fargate for `src/tac_bridge` (image from its Dockerfile, repo-root context, arm64, port 8080), tasks in private subnets that accept traffic only from the ALB, egress on 443 only.
- The ALB (see the two modes above) has access logs (private S3, SSE-S3), the 900 s idle timeout and health check `/health`.
- In CloudFront mode the stack also holds the distribution (`PriceClass_100`, HTTP/1.1 only, HTTPS viewers only, caching disabled, all HTTP methods, an origin request policy that forwards all viewer headers and query strings and no cookies), the VPC origin (HTTP only, read and keep-alive timeouts from context) and the CLOUDFRONT-scope web ACL. In CloudFront mode the internal ALB's HTTP listener returns a fixed 403 unless the request carries the secret `X-Origin-Verify` header (above).
- Twilio credentials arrive as task-definition `secrets`.
- The task role has the fixed name `owlbank-<stage>-bridge-task`. It may also call `elasticloadbalancing:DescribeTargetHealth` (on `*`: no resource-level permissions), and the container gets its target group's ARN as `BRIDGE_TARGET_GROUP_ARN`: before handing calls over at a planned stop, the bridge waits until its own target is draining and checks that another target is healthy. It also gets `BRIDGE_DRAIN_S`, the deregistration delay, so each hand-over pass ends before the drain does. The target group's healthy threshold is 2 (15 s interval), so a new task counts as healthy after about 30 s.
- WAF logs go to `aws-waf-logs-owlbank-<stage>-alb` (custom domain) or `-cloudfront` (CloudFront mode), with `authorization`, `cookie`, `x-twilio-signature` and the query string redacted: the query carries the WebSocket nonce.
- **With `bridgeHosting=fargate`** the stack also holds the planned-stop path: the `bridge_stop_marker` Lambda (arm64, 128 MB, 10 s; `PutItem` on `bridgestops` only), an EventBridge rule on the default bus (`source` `aws.ecs`, `ECS Task State Change`, this cluster and service, `desiredStatus` `STOPPED`) that targets it with a 10-minute maximum event age, an SQS dead-letter queue (CMK, TLS only, 14-day retention) for events that can't be delivered or written, and two alarms into the alarm topic: `BridgeStopMarkerFailedAlarm` (the queue has a message) and `BridgeStopMarkerErrorsAlarm` (the Lambda errored). The container gets `OWLBANK_TABLE_BRIDGESTOPS` and the task role `dynamodb:GetItem` on that table only. None of it exists with `agentcore`. How the pieces move a call is in the production guide, "How a planned stop moves a call".
- The web ACL allows only `GET /ws` and `POST /webhook` (not `/health`: the ALB's health checks never pass the WAF).
- Alarms: ALB and target 5XX, UnHealthyHostCount, RunningTaskCount below `bridgeDesiredCount`, `BridgeAtCeilingAlarm` (with `bridgeMaxTasks`: the desired task count at the ceiling for three whole 5-minute periods), WAF BlockedRequests spike, CloudFront 5xx error rate above 5% (CloudFront mode), and TAC's WebSocket signature-failure log lines.
- **With `bridgeHosting=agentcore`** the stack holds none of the ECS, ALB, CloudFront or WAF resources: instead the Runtime, its execution role (same construct ID `TaskRole` and fixed name `owlbank-<stage>-bridge-task`, with a `bedrock-agentcore.amazonaws.com` trust, so the token key policy is unchanged), its security group (VPC mode), its log group, the presign role, the relay parameter (the Runtime ARN) and the dormant retained resources (above).

**OwlBankCompute**

- Six Lambdas (`frontdoor`, `auth_service`, `bank_tools`, `level0_tools`, `context_api`, `flex_authorizer`), plus `runtime_warmer`, `model_poller`, `conversation_sweep` and `recap_writer` when their features are on, Python 3.12 arm64, each with its own role and a CMK-encrypted log group.
- The front door and auth service roles have the fixed names `owlbank-<stage>-frontdoor` and `owlbank-<stage>-auth-service` (the token key policy names them); the auth service role gets `kms:Encrypt` on the token key only (`WelcomeSealing`, with the `call_sid` condition).
- Errors and Throttles alarms per function, a metric filter plus alarm on the front door's `security: rejected request` log line, and one on its `slot_mode_invalid` line (`SlotModeInvalid`, 1 in 5 minutes).
- Each role reads and writes only the tables its handler uses (`ACCESS` in `compute_stack.py`; `context_api` reads `calls`, `segments`, `policy` and `catalog`, the catalog for the text the Flex screen pop withholds), and every role that reads the catalog also gets `CatalogScan`, `dynamodb:Scan` on the catalog table only (no index), because the catalog reloads with one paginated Scan (the bridge task role too); no new KMS statement.
- The front door gets `OWLBANK_SLOT_MODE_CEILING`, `OWLBANK_RESOLVER_MODEL_ID`, `OWLBANK_SPEECH_LOG` and `OWLBANK_SPEECH_LOG_REDACTION`, and its role a `SlotResolver` statement (`bedrock:InvokeModel` on the inference profile and its models) only when `slotModeCeiling` isn't `deterministic`.
- The bundle is `owlbank/`, `lambdas/`, `scripts/hash_tool.py` and `data/faq.json`, staged into `build/lambda-src`.
- A dependency layer comes from `build/lambda-deps`.
- `bank_tools` and `level0_tools` have the fixed names `owlbank-<stage>-bank-tools` and `owlbank-<stage>-level0-tools`, so the Agent and Bridge stacks name them by ARN without a stack reference.
- The front door reads the relay host at start-up from the Bridge stack's SSM String parameter `/owlbank/<stage>/bridge/relay` (`OWLBANK_RELAY_PARAMETER`; `ssm:GetParameter` on that parameter only) and builds `wss://<relay host>/ws`, where the host is the Bridge stack's distribution domain (CloudFront mode) or `relay.<domain>`; with `bridgeHosting=agentcore` the parameter holds the Runtime ARN, and Compute adds the `runtime_warmer` Lambda.
- No export connects Bridge and Compute.
- The Gateway's `level0_tools` target is created here (it needs the function to exist).
- With `agentcore` the front door also gets `sts:AssumeRole` on the presign role, `lambda:InvokeFunction` on the warmer and `bedrock-agentcore:StopRuntimeSession` on the Runtime, and the warmer gets `InvokeAgentRuntime` only, plus an alarm on the warmer's `runtime_prewarm_failed` lines with a throttling or quota code.

**OwlBankApi**

- A REST API with WAF and stage throttling: `POST /voice/{incoming,language,factor,connect-action,status,partial,enqueue-action}` goes to `frontdoor` (`partial` is the Gather `partialResultCallback` for early digits, answered 204; `enqueue-action` is the `<Enqueue>` `action`), and `GET /context/{journal_ref}` goes to `context_api` behind the `flex_authorizer` REQUEST authorizer (`X-Flex-Token`, no result cache: every request is validated).
- `OwlBankApi` deploys after `OwlBankCompute`: it invokes the front door's `live` alias.
- `OPTIONS` goes to the Lambda without the authorizer.
- With `domainName`, the API runs on `voice.<domain>` and `execute-api` is turned off; without it, the default `execute-api` endpoint stays on (`https://<id>.execute-api.<region>.amazonaws.com/v1/voice/...`).
- WAF logs go to `aws-waf-logs-owlbank-<stage>-api` (`authorization`, `cookie` and `x-twilio-signature` redacted).
- The web ACL also blocks any `/voice/*` request with no `Authorization` header (`AuthorizationHeaderRequired`: Twilio always sends Basic credentials).
- Alarms: API 5XX and a WAF BlockedRequests spike.

**OwlBankAdmin**

- Optional (`adminConsole`): the admin console; see "The admin console" below.
- A Cognito user pool (admin-created users only, groups `admin`, `admin-editor`, `admin-viewer`, managed login with authorization code + PKCE, TOTP MFA at `prod`), the site (private S3 bucket, CloudFront with origin access control, CSP/HSTS headers, CLOUDFRONT web ACL), the `admin_audit` table (CMK, TTL), the admin API (regional REST API, Cognito authorizer and a Lambda proxy on every route, regional web ACL) and its Lambda `lambdas.admin_api` (role: `GetItem`/`Query`/`PutItem` on the policy, catalog and audit tables only, plus `PolicyBatchRead` (`dynamodb:BatchGetItem` on the policy table) and `CatalogScan` (`dynamodb:Scan` on the catalog table) for the cache reloads, and the user-management actions on the one pool).
- The API is served from the console's own CloudFront domain under `/api/*`, so there is no CORS. Nothing in the call path depends on it.

## Context parameters

| Key | Default | Meaning |
|---|---|---|
| `accountId` | `111111111111` (fake) | Target account |
| `region` | `us-east-1` | Target region |
| `stage` | `dev` | `dev`, `test` or `prod`. `developerPhone` and `testNumbers` are rejected in `prod`. `prod` also retains log groups (1-year retention) and turns on DynamoDB and ALB deletion protection. The stage is in the fixed role, web ACL, log group, topic and analyzer names |
| `domainName` | unset | Unset: the **CloudFront mode** (requires `region` `us-east-1`, and `stage` `dev` or `test`: `stage=prod` without a domain fails synth). Set: the custom-domain mode, with the API on `voice.<domain>` and the bridge on `relay.<domain>`, and `execute-api` off. Requires `certificateArn` |
| `certificateArn` | unset | ACM certificate for the API domain and the ALB, in the custom-domain mode (required there, ignored otherwise) |
| `developerPhone`, `testNumbers` | unset | Owned numbers in E.164 form (for example `+14155550123`), published as the `SeedOwnedNumbers` output for `scripts/seed.py`, in dev and test only |
| `bridgeDesiredCount` | `1` | Number of Fargate tasks. Default for a first deployment; production runs 2 or more across AZs (the production guide recommends `2` as the autoscaling floor, with `bridgeMaxTasks` set). Keep it at `1` in the first-deploy order below (the secrets are real and the configuration ID exists before the bridge starts). Use `0` only to deploy the Bridge stack before the secrets are written (its tasks cannot start on the placeholder secrets and the deploy would roll back), then redeploy with `1`. Never combine `0` with `bridgeMaxTasks`: synth fails. With `bridgeMaxTasks` set, this is the autoscaling floor |
| `bridgeMaxTasks` | unset | Turns on bridge autoscaling (Fargate only): the service scales between `bridgeDesiredCount` and this ceiling on average CPU. 2 to 50, more than `bridgeDesiredCount`; not with `bridgeDesiredCount=0` and not with `bridgeHosting=agentcore` (synth fails). Unset: a fixed task count. Adds the scaling target and policy, `BridgeAtCeilingAlarm` and the `BridgeAutoscaling` output; uses AWS's service-linked role for Application Auto Scaling, so no IAM is added. With it set, the stack states no task count, so a deploy keeps the running count |
| `bridgeScaleCpuTarget` | `30` | The average CPU percentage (of the task's CPU) the autoscaling holds, 10 to 90. Scale-out cooldown 60 s, scale-in 600 s or the drain if longer. Needs `bridgeMaxTasks` (synth fails without it). The default is set for latency, from a Fargate load run at 1 vCPU: replies and the event loop's stalls stay flat up to about 31 % CPU (production guide, section 1, "Load test and scale-out"). Rerun the bench before you raise it or change `bridgeCpu` |
| `bridgeCpu` | `1024` | The Fargate task's CPU units: `512`, `1024` or `2048` (0.5, 1 or 2 vCPU), with memory of twice that in MiB (1, 2 or 4 GB). A blank value means the default; any other value, or `bridgeHosting=agentcore` (the Runtime sizes itself), fails synth. 512 is too small under load: the task's CPU quota stalls the event loop for seconds. A change replaces every task (a rolling deploy with the drain) |
| `modelIds` | the Region's geography profiles of Haiku 5.5, Haiku 4.5 and Sonnet 5.5 (`us.` in `us-east-1`) | The agent's models in preference order, one to three inference-profile IDs, as a JSON list (`-c modelIds='["us.anthropic.claude-haiku-5-5"]'`) or comma-separated. `OWLBANK_MODELS` on the bridge (both hostings): a JSON list of entries with `id`, `thinking`, `max_tokens`, `text_release` and `prompt_caching`. A list of one gives a single model (no failover). Each entry must be the deployment Region's geography profile (`us.` from a US Region) or an explicit `global.` profile, which prints a synth warning: it may be processed in any commercial Region. Another geography's profile, a bare model ID, a repeat, or more than three entries fail synth. The bridge role may invoke exactly the listed entries, each only through its profile. Run `scripts/preflight.py` first: it checks each entry live and prints the `-c modelIds=...` to use |
| `modelParams` | unset | Per-entry overrides as a JSON object keyed by a `modelIds` entry: `{"<model id>": {"thinking": ..., "max_tokens": ..., "text_release": ..., "prompt_caching": ...}}`, each field optional. `thinking`: `adaptive`, `off`, `default`, `between_tools` or `enabled:<budget>` (budget at least 1024, below `max_tokens`); `max_tokens` 64 to 8192; `text_release` `stream` or `message`; `prompt_caching` `on` or `off`. `promptCaching` sets every entry and `modelParams` overrides it. An entry starts from its model's known defaults (Haiku 5.5 and Sonnet 5.5: `adaptive` + `stream`; any other model, Haiku 4.5 included: `off` + `message`; 2000 tokens with reasoning, 1000 with `off`), then `promptCaching` (every entry), then this. Example: `-c 'modelParams={"us.anthropic.claude-haiku-5-5":{"thinking":"off","text_release":"message"}}'`. A key not in `modelIds`, an unknown field, `stream` with `off`, or a thinking the model refuses (Haiku 4.5 `adaptive`; Sonnet 5.5 `off`; Haiku 5.5 and Sonnet 5.5 `enabled:`) fails synth naming the entry |
| `failoverTest` | `off` | Test-only latency injection for exercising model failover: a delay in seconds, above 0 and at most 30 (`-c failoverTest=6`), added before the preferred (first) entry's first token. Sets `OWLBANK_FAILOVER_TEST=<seconds>` on the bridge (both hostings) and on the poller, so its recovery pings are delayed too (deploy `OwlBankBridge` and `OwlBankCompute`); unset or `off`, no variable is set. Any value at `stage=prod` fails synth, and so does anything but `off` or a number in range. Remove it after the test (deploy `OwlBankBridge` without it) |
| `modelFailover` | `on` | Model failover on or off. The `modelstats` table in `OwlBankData` is always built, whatever this setting (fixed name `owlbank-<stage>-modelstats`, on demand, the stack's CMK, TTL `expires_at`, no Streams, no point-in-time recovery, no index; retained, and deletion-protected at prod like the other tables), so switching the setting never deletes it. `on` with two or more `modelIds` entries uses it: the table's consumed-write alarm at twice the sampling budget; the `model_poller` Lambda in `OwlBankCompute` (arm64, 128 MB, every minute; it queries the samples, reads and writes the state record, reads the `model_failover` policy section (`OWLBANK_TABLE_POLICY`), and pings and rechecks every listed entry); `OWLBANK_TABLE_MODELSTATS` on the bridge, whose role may update sample items (partition `samples`) and read the state record (partition `state`) only (the partitions are fixed values, not the stage: each stage has its own table); and the alarms (state not refreshed for 3 minutes, every entry degraded or unavailable, `model_unavailable` at once, with its own alarm naming the preferred entry, and `ActiveRank` above 0 for 15 minutes). `off`, or a list of one, deploys the single-model shape: only the first entry reaches IAM and `OWLBANK_MODELS`, and none of the above exists except the empty, unused table. `failoverTest` with `off` or a list of one fails synth. Turning it on or off is a deploy of `OwlBankData`, `OwlBankCompute` and `OwlBankBridge` (`--all` order is fine: the table is named by its fixed name, not exported, and a bridge without the table falls back to its in-process view of model health). Anything else fails synth |
| `resolverModelId` | `us.anthropic.claude-haiku-5-5` | The front door's slot resolver model (`OWLBANK_RESOLVER_MODEL_ID`). A US cross-Region inference profile: preflight checks invocation logging in every Region it routes to |
| `twilioOutputs` | unset | Path (relative to `infra/`) to the `scripts/twilio_setup.py` output, e.g. `twilio.context.json`. It must hold IDs only: a key that looks like a secret is rejected |
| `verifyServiceSid` | from `twilioOutputs` | `OWLBANK_VERIFY_SERVICE_SID` for `auth_service` |
| `twilioPhoneNumber` | unset | `TWILIO_PHONE_NUMBER` for the bridge. Pass it on the command line (the context rule) |
| `basicAuthUser` | `owlbank` | The user name in the generated `owlbank/twilio/basic-auth` secret: 1 to 64 characters from `A-Za-z0-9._-` |
| `albIdleTimeoutSeconds` | `900` | ALB idle timeout |
| `deregistrationDelaySeconds` | `300` | Target group deregistration delay, 0 to 3600. A bridge deploy or a scale-in waits up to this long for calls to end, and the load balancer then closes any call still open (the container's stop timeout is 120 s). Synth warns below 140 s on Fargate. The scale-in cooldown is the longer of 600 s and this value |
| `natGateways` | `1` | Default for a first deployment; production: use 2 for AZ-independent egress |
| `flexOrigin` | `https://flex.twilio.com` | CORS origin on the gateway responses |
| `alarmEmail` | unset | Email subscribed to the alarm topic. Unset: no subscription |
| `wafApiRateLimit` | `2000` | API web ACL rate rule, requests per 5 minutes per IP. Sized for a test account, where Twilio calls from a handful of egress IPs at low volume. Every Twilio webhook shares those IPs, so a low per-IP limit throttles all calls at once: **production raises it after a load test**. The API stage throttling (50 rps, burst 100) is the volume control |
| `wafManagedRuleMode` | `count` in `dev` and `test`, `block` in `prod` | `count` or `block` for the three AWS managed rule groups on every web ACL (CloudFront, API, public ALB). `count` runs them with override action Count, so nothing they match is blocked and the WAF logs show what would have been (the first deploy can't lose Twilio's handshake to a false positive). `block` enforces them, with `SizeRestrictions_BODY` set to Count on the CloudFront ACL and replaced by a path-scoped rule (`/webhook` may send more than 8 KB). The CloudFront ACL's body inspection limit is always 64 KB. How to read the logs and switch: production guide, section 3 |
| `s3PublicAccessBlockMode` | `explicit` | `explicit` sets all four Block Public Access settings on every bucket the stacks create (the default and the recommendation; the shipped `cdk.json` leaves the key unset). `account` omits that property, for an account whose organization SCP (service control policy) denies `s3:PutBucketPublicAccessBlock`: S3's default for new buckets plus the account-level setting protect the bucket, and `preflight.py --post-deploy` verifies it. Anything else fails synth. Ownership enforced, no ACLs, SSL-only, encryption, and no public policy hold in both modes |
| `manageApiGatewayAccountRole` | preflight's cached decision (`owlbank:apigw-account-role:<account>:<region>` in `infra/cdk.context.json`); the placeholder account: `false`; a real account with neither: synth fails | `true` or `false`: whether `OwlBankApi` creates the account's API Gateway CloudWatch logging role and the `AWS::ApiGateway::Account` setting (one per account and Region). The flag wins, except that `true` fails synth when preflight found a role that is not OwlBank's, and `false` fails synth when preflight found no working role (`none`). Both the Api and admin stages log, so API Gateway rejects them while the account has no logging role: let the stack manage it (`true`, or leave the flag out), or set a role in the account and rerun preflight. Both resources are always `Retain`. **`false` on an existing deployment is safe only after a deploy that already carries the `Retain` policy: deploy once with `true` (or the cached decision) first, because dropping the resources from a template whose deployed policy is still `Delete` makes CloudFormation delete the role and every other API in the Region loses its logs.** Preflight rewrites the cache on every run; run it with a `--region` that matches `cdk.json` |
| `originVerifySecretVersion` | unset | CloudFront mode. Pins the `X-Origin-Verify` dynamic references to a secret version ID, so a rotated value is picked up on the next deploy (CloudFormation re-reads a dynamic reference only when the resource changes). See the production guide for the rotation steps |
| `wafAlbRateLimit` | `1000` | ALB web ACL rate rule, requests per 5 minutes per IP. The same shared-egress caveat applies: raise it before load tests |
| `wafCloudFrontRateLimit` | `10000` | CloudFront web ACL rate rule (CloudFront mode), requests per 5 minutes per IP. High on purpose, like the API's: Twilio's shared egress IPs carry every call |
| `cloudFrontOriginReadTimeoutSeconds` | `60` | VPC origin response timeout, 1 to 120 (the quota is raisable). For a WebSocket the idle limit is CloudFront's own 10 minutes |
| `cloudFrontOriginKeepaliveTimeoutSeconds` | `60` | VPC origin keep-alive timeout, 1 to 300 |
| `cloudFrontOriginPrefixListId` | `pl-3b927c52` | ID of `com.amazonaws.global.cloudfront.origin-facing` in us-east-1. **Verify it before the first deploy** (read-only): `aws ec2 describe-managed-prefix-lists --filters Name=prefix-list-name,Values=com.amazonaws.global.cloudfront.origin-facing --region us-east-1` |
| `logLevel` | `INFO` | `DEBUG`, `INFO`, `WARN` or `ERROR` (case-insensitive; `WARNING` = `WARN`). Sets the Lambdas' application and system log level and `OWLBANK_LOG_LEVEL` (Python names, so `WARNING`) on every Lambda and the bridge container. An invalid value falls back to `INFO` with a synth warning. Lambda system logs have no `ERROR` level, so `ERROR` maps to `WARN` there. `TWILIO_LOG_LEVEL` stays `INFO` |
| `owner`, `costCenter`, `dataClassification` | `unassigned`, `unassigned`, `confidential` | Values of the `owner`, `cost-center` and `data-classification` tags on every resource |
| `lambdaMemoryMb`, `lambdaProvisionedConcurrency` | `1024`, `1` | Start-up latency. With the phone slot's settle wait on (`OWLBANK_PHONE_SETTLE_MS`, off by default), size it to cover that too (about 4–5 front-door seconds per keyed phone answer; production guide, "How the IVR collects answers") |
| `acceptSpokenFactors` | `true` in every stage, `prod` included | A ceiling over each slot's `keypad_only`: `true` lets a factor prompt take spoken digits as well as keypad unless the slot itself is `keypad_only`; `false` makes every verification factor keypad-only. Risk of `true` in prod: a spoken factor can be overheard and passes through Twilio speech recognition (production guide, "Spoken verification digits"). `OWLBANK_ACCEPT_SPOKEN_FACTORS` on the front door and the admin API, which records each change in the audit log at its next cold start (turning it on is a security change). Pass it on every `OwlBankCompute` and `OwlBankAdmin` deploy if not the default |
| `slotModeCeiling` | `assisted` | The most permissive slot mode this deployment allows: `deterministic`, `assisted` or `generative`; anything else fails synth. The effective mode of each slot is the more restrictive of this and the console's setting, which can only lower it. `deterministic`: the front door never calls Bedrock and its role has no Bedrock statement; `generative`: also needs the console's admin-only `generative_enabled`. `OWLBANK_SLOT_MODE_CEILING` on the front door and the admin API: deploy `OwlBankCompute` and `OwlBankAdmin` with the same value, and pass the same value to `preflight.py --slot-mode-ceiling`. Code review only: never in the console or the policy table (production guide, "How the IVR collects answers") |
| `speechLog` | `on` | The speech log of Gather turns: `on` adds the turn's transcript to the front door's `factor_answer` line as `speech`, the value of a sensitive slot or a login factor replaced by its placeholder whatever `speechLogRedaction` says; `off` logs none. `OWLBANK_SPEECH_LOG` on the front door; anything but `on` or `off` fails synth. With redaction off, free text said at a non-sensitive prompt is logged as said (production guide, "The speech log of Gather turns") |
| `speechLogRedaction` | `on` in every stage | `on`: that text also passes through the transcript redaction (the policy's `redaction` setting); a failed check logs `[withheld]`. `off` (for debugging) logs it after the placeholders only. One Comprehend call per spoken answer; no new IAM (the front door already has `comprehend:DetectPiiEntities`). `OWLBANK_SPEECH_LOG_REDACTION` on the front door; anything but `on` or `off` fails synth |
| `slotDebug` | `false` | Debug content for troubleshooting slot resolution, `stage=dev` only: `true` (`-c slotDebug=true`) adds to each front-door `slot_trace` line of a resolver call, marked `debug: true`, the resolver's request, the caller's words and the model's reply, unredacted (the log handler's scrubs still apply). Nothing else gets it: not the journal, task attributes, Flex, the agent or Memory. Sets `OWLBANK_SLOT_DEBUG=1` and `OWLBANK_STAGE` on the front door only (deploy `OwlBankCompute`), which logs a WARN at start; `true` at any other stage fails synth, and a front door outside `dev` that gets the variable ignores it and logs an ERROR. Not sticky: the next `OwlBankCompute` deploy without it turns it off, which is how to end a debugging session. `scripts/resolver_trace.py <CallSid> --profile <profile>` prints a call's `slot_trace` lines and, with `--out <file>`, writes resolver cases drafted from the debug ones for you to complete. Anything but `true` or `false` fails synth |
| `scriptedBargeIn` | `any` | How the caller may interrupt a scripted read-out spoken as the Conversation Relay greeting: `any`, `speech`, `dtmf`, `none` |
| `reuseConversation` | `true` | One Orchestrator conversation per call. Sets the front door and the bridge together; see the production guide before switching it on a live system |
| `speechTimeout` | `3` | The front door's Gather `speechTimeout` for spoken digits: whole seconds 1 to 10, or `auto` (which drops `speechModel`, so Twilio's default model is used). `OWLBANK_SPEECH_TIMEOUT` on the front door |
| `keypadTimeout` | `3` | The front door's Gather `timeout` for every slot question: whole seconds 1 to 10. Twilio uses it for the first key, between keys and for the caller to start speaking. Silence is asked again, never a decline. The language menu stays 3 s. `OWLBANK_KEYPAD_TIMEOUT` on the front door |
| `confirmSpeechTimeout` | `2` | The same for spoken yes or no confirmations. `OWLBANK_CONFIRM_SPEECH_TIMEOUT` |
| `earlyDigits` | `true` | End a spoken-digit Gather as soon as a partial result holds the whole answer: `partialResultCallback` to `POST /voice/partial`, then a Twilio REST call update. `false` ends the Gather on its own timeout only. Uses the front door's existing read of the Twilio API key secret |
| `aiKeypadShortcuts` | `on` | Keypad shortcuts in the AI session: `1` yes, `2` no, `0` hands the call to an agent (with Flex; otherwise the briefing), `9` repeats the last answer. `off` removes the keypad shortcuts from the TwiML. Trade-off: with `on` the bridge reads the digits but never sends them to the model; `off` leaves digits unread in the AI session. `OWLBANK_AI_KEYPAD` on the front door and the bridge (both hostings): deploy `OwlBankCompute` and `OwlBankBridge` together; anything but `on` or `off` fails synth |
| `humanLegConversation` | `on` | Flex mode only (without Flex the default has no effect): keep the Orchestrator conversation through the human leg. `on` adds `POST /voice/taskrouter` (also added by `callObservability=on` in Flex mode) and `POST /voice/transcription` to `OwlBankApi` (front door, signature checked in the handler, in the WAF allow-list) and `OWLBANK_HUMAN_LEG_CONVERSATION` plus, with `workspaceSid` in `twilioOutputs`, `OWLBANK_TASKROUTER_WORKSPACE_SID` on the front door. Human-leg transcription itself is the policy item `human_leg`, not this flag. Deploy `OwlBankCompute` and `OwlBankApi` together; anything but `on` or `off` fails synth |
| `contextApiRestrictedKey` | `on` | Creates the secret `owlbank/twilio/context-api-key` in `OwlBankData` (placeholder until `twilio_setup.py --phase pre` creates a Twilio Restricted key that may only read a task and list its reservations, and writes it there) and points the Context API's `OWLBANK_SECRET_TWILIO_API_KEY` and its one secret read grant at it, so the Context API never holds the Standard key. Until the key is written the Context API can't read TaskRouter and answers 503. `off`: the Context API reads `owlbank/twilio/api-key` (pass `--skip-context-api-key` to the setup script). Either way it gets `OWLBANK_TASKROUTER_WORKSPACE_SID` from `twilioOutputs.workspaceSid` (without it the Context API answers 503). Turning it off: deploy `OwlBankCompute` first, then `OwlBankData` |
| `timezone` | `America/New_York` | The bank's IANA time zone, for the date and time line in the agent's system prompt |
| `memoryTraitGroups` | `Contact,WebActivity` | Comma-separated Memory trait groups whose traits may reach the agent for a verified caller (`OWLBANK_MEMORY_TRAIT_GROUPS` on the bridge, the front door and the auth service, which reads the traits to choose the welcome offer). Each name matches `[A-Za-z0-9_.-]{1,64}`, 1 to 10 names, no duplicates; anything else fails synth. Trade-off: every group listed is customer data in the prompt, so list only what the agent needs; leaving out `WebActivity` turns the web-activity offer and welcome off |
| `webActivityMaxAgeHours` | `24` | Oldest web activity the agent is offered, in whole hours, 1 to 8760 (`OWLBANK_WEB_ACTIVITY_MAX_AGE_HOURS` on the bridge and the auth service). Anything else fails synth. Trade-off: a longer window offers older interest the caller may no longer have; a shorter one misses a visit from yesterday |
| `promptCaching` | `on` | `on` adds Bedrock prompt caching to the agent's model calls, for every `modelIds` entry (`prompt_caching` in `OWLBANK_MODELS`) unless `modelParams` overrides it. Pass `off` to turn it off for every entry (the same `modelParams` override still wins per entry). Anything else fails synth |
| `promptCacheTtl` | `5m` | How long Bedrock keeps the agent's cached prompt prefix: `5m` or `1h`, one value for the whole deployment (`OWLBANK_PROMPT_CACHE_TTL` on the bridge, both hostings). With `5m` no cache point carries a `ttl`. With `1h` the tools point and the static-system point carry `"ttl": "1h"`; the messages point stays at 5 m. Cost: a cache write is 1.25x the base input price with `5m` and 2x with `1h`, a read is 0.1x for Haiku 5.5 and Haiku 4.5 and 0.05x for Sonnet 5.5, so `1h` pays off only when the same prefix is reused after more than five minutes but within the hour, such as steady traffic with gaps. Every default-list model supports both. Passing `1h` while every entry has caching off prints a synth warning (it has no effect). Anything else fails synth |
| `adminConsole` | `true` in `dev` and `test` in `us-east-1`, `false` in `prod` and other Regions | Deploy `OwlBankAdmin`. `true` outside `us-east-1` fails synth: the console's CLOUDFRONT-scope web ACL must live there |
| `adminEmail` | unset | Email of the first console user, created as an `admin`; Cognito emails them a temporary password. Pass it on the command line only (`-c adminEmail=...`), never in `cdk.json`. Unset: no user is created |
| `adminOriginVerifySecretVersion` | unset | Pins the console's `X-Origin-Verify` dynamic references (the `/api/*` origin header and the API web ACL rule) to a secret version ID, as `originVerifySecretVersion` does for the bridge. Set it after rotating `owlbank/<stage>/admin/origin-verify` |

**Call observability keys** (`infra/owlbank_infra/config.py`; production guide, section 6, "Call observability"). One switch, `callObservability`, turns on everything: OpenTelemetry traces from the bridge and the front door, Strands' metrics as EMF, the metric filters, the anomaly detection and ceiling alarms, the call timeline query, and the traces log group `/owlbank/traces/bridge` with its key, stream, X-Ray resource policy and `TraceReader` role. Off, none of it is synthesized and no OpenTelemetry variable is set. Every key is validated whether the switch is on or off (a typo fails synth immediately, not the day you turn it on), and any other key given with `callObservability=off` prints a synth warning that it has no effect. Pass them on **every** deploy of the stacks that read them (the context rule); an omitted `callObservability` removes the feature.

| Key | Default | Meaning and trade-offs |
|---|---|---|
| `callObservability` | `off` | `off` or `on`; anything else fails synth. `on` changes `OwlBankBridge` (traces group and key, X-Ray grant `xray:PutTraceSegments`, `OWLBANK_*` variables, metric filters, alarms, timeline query), `OwlBankCompute` (an OpenTelemetry layer on the front door only, its variables, three step-timing metric filters) and `OwlBankApi` (in Flex mode only, the `/voice/taskrouter` route and its WAF allow-list entry), and `OwlBankData` only with `tracesEnableTransactionSearch`. Run `uv run python scripts/build_lambda_deps.py` first (it builds the `lambda-otel` layer), and `preflight.py` (it fails when Transaction Search is off). Cost: nothing off; about $0.02 to $0.08 per 1,000 calls for traces and about $35 to $45 a month for metrics and alarms (estimates; basis in the production guide, section 6). The front door's cold start grows by about 250 ms: provisioned concurrency (`lambdaProvisionedConcurrency`) hides it |
| `traceSampleRate` | `1.0` | 0.0 to 1.0; anything else fails synth. The share of **calls** traced (`OWLBANK_TRACE_SAMPLE_RATE` on the bridge and the front door): one decision per call, from the CallSid, so a call has all its spans or none. Metrics and alarms cover every call whatever it is. Lower it to cut trace cost; 1.0 until a load test sizes it. Sampling is a Bridge and Compute setting: deploy both with the same value |
| `traceContent` | `off` | `off`, `redacted` or `full`; anything else fails synth, naming the setting. What the bridge's spans carry of the agent's text (`OWLBANK_TRACE_CONTENT`): `off` none; `redacted` text after the transcripts' redaction (Comprehend plus the exact-value scrub); `full` text as is. **`full` at `stage=prod` fails synth** (also with the switch off). Anything but `off` prints a synth warning and the bridge logs `trace_content: <value>` at start-up. Front-door spans never carry text. A Bridge setting; changing it back to `off` resets the traces group's retention (runbook, "Call observability") |
| `traceContentRetentionDays` | `7` | One of 1, 3, 5, 7, 14 or 30 (the CloudWatch Logs values up to 30 days); anything else fails synth. The traces log group's retention **while `traceContent` isn't `off`**. With `off` the group follows the stage's log retention (1 month in dev and test, 1 year at `prod`). Shorter limits how long exported text lives; it can't be shortened for spans already written except by waiting |
| `tracesEnableTransactionSearch` | `false` | `true` or `false`. `true` lets `OwlBankData` enable X-Ray Transaction Search (the CloudWatch Logs resource policy and the trace segment destination). It is **account-wide**: every X-Ray trace in the Region goes to CloudWatch Logs (`aws/spans`). Use it only in a dedicated account; otherwise run the two commands `preflight.py` prints, as the account owner decides |
| `ttftCeilingSeconds` | `3` | 0.1 to 60. The fixed backstop alarm on the model's time to first token (average over 5-minute periods, three in a row). Each anomaly detection alarm needs about two weeks of data to learn its band, and a slow drift can become the new normal, so each has a ceiling alarm. Too low alarms on normal calls |
| `turnWaitCeilingSeconds` | `5` | 0.1 to 60. The ceiling on the caller's wait per turn (p90) and, in seconds, on a model call's latency and on any one tool call's duration |
| `silenceCeilingSeconds` | `4` | 0.1 to 60. The ceiling on the silence after the caller stops speaking, until the bridge's first text token (p90) |
| `tokensPerCallCeiling` | `60000` | 1 to 10,000,000. The ceiling on input plus output tokens per call (an upper bound: two calls in one period can together exceed it) |

The error-rate alarms have no setting: above 5 % of turns, or of the agent's tool calls, in 15 minutes.

**AgentCore hosting keys** (`infra/owlbank_infra/config.py`; "Two bridge hostings" above). Every key is checked against its domain on both hostings, so a typo fails synth either way. Like every key, pass them on every deploy (the context rule): a deploy without `-c bridgeHosting=agentcore` is a switch back to Fargate.

| Key | Default | Meaning and trade-offs |
|---|---|---|
| `bridgeHosting` | `fargate` | `fargate` or `agentcore`; anything else fails synth, naming the allowed values. `agentcore` with `reuseConversation=false` fails synth, naming both keys. Switching in either direction is a stack update of Bridge and Compute (and Api), not a new stack; see "Deploying `bridgeHosting=agentcore`" below for the order and the hazards |
| `bridgeImageDigest` | unset | `sha256:` and 64 lowercase hex digits, the digest `push_bridge_image.py` prints; any other form fails synth. Required by `OwlBankBridge` with `agentcore` (synth fails without it, pointing at the push script); not read by Fargate. Every bridge code change on `agentcore` is a new push and a Bridge deploy with the new digest: `cdk deploy` doesn't build this image |
| `agentcoreNetworkMode` | `vpc` | `vpc` or `public`. **`vpc`**: the Runtime runs in the private subnets whose AZ ID AgentCore supports, with egress through the NAT, flow logs and the DynamoDB gateway endpoint, as the Fargate task has; synth needs the AZ map that `preflight.py --agentcore` caches (below), and tearing a VPC-mode Runtime down is slow (hazards). **`public`**: no VPC, so no NAT gateway to pay for, and `OwlBankNetwork` is left out of the app; synth warns that the mode gives up egress control, VPC flow logs and the DynamoDB gateway endpoint. On `fargate` an explicit value is ignored with a warning. See the production guide, "Opting in to public networking for the Runtime" |
| `agentcoreNetworkModeAck` | unset | Its only accepted value is `public-at-prod` (anything else fails synth). Required with `stage=prod` and `agentcoreNetworkMode=public`; synth fails without it |
| `agentcoreIdleTimeoutSeconds` | `900` | The Runtime's idle session timeout (`LifecycleConfiguration.IdleRuntimeSessionTimeout`), whole seconds from 60 and below the fixed maximum lifetime of 28800 (so at most 28799). While a call has a socket open the bridge's `/ping` says `HealthyBusy` and the session stays; the timeout runs while no socket is open: during a scripted step, a Flex queue wait, or after a call whose `StopRuntimeSession` failed. **Longer**: a caller who comes back from a scripted step or a queue reaches the same microVM (`history=cached`), and an orphaned session is billed for longer. **Shorter**: idle sessions end sooner, and a later return boots a new microVM whose agent reloads from Memory (`history=reload`, about 250 ms plus the boot) |
| `agentcoreSessionQuota` | `5000` in `us-east-1` and `us-west-2`, else `2500` | The account's active-session quota, 1 to 1,000,000. It sets nothing at AWS: it is the basis of the alarm on `ActiveSessionCount` at 80 % of it. `preflight.py --agentcore` warns when it differs from Service Quotas; raise the quota there, then this value |
| `agentcoreSingleAzAck` | `false` | VPC mode only. When just one of the VPC's two AZs has a supported AZ ID, synth warns (no AZ redundancy for the Runtime) and, at `stage=prod`, fails unless this is `true` |
| `availabilityZones` | unset (`<region>a`, `<region>b`) | Exactly two distinct AZ names in `region`, as a list, a JSON list string or `a,b`; anything else fails synth. **The only setting that changes the VPC: setting or changing it replaces the VPC and its subnets** (on both hostings). Use it only when preflight reports that none (or, at prod, only one) of the default AZs has a supported AZ ID, and pass the same names to `preflight.py --availability-zones` |

**The AZ map (VPC mode).** AgentCore VPC mode supports only some AZ **IDs** (us-east-1: `use1-az1`, `use1-az2`, `use1-az4`; `AGENTCORE_SUPPORTED_AZ_IDS`), while the VPC is built from AZ **names**, whose IDs differ per account. `preflight.py --agentcore` reads the account's name-to-ID map (`DescribeAvailabilityZones`, read-only) and caches it in `infra/cdk.context.json` under `owlbank:az-ids:<account>:<region>`; that file holds the account ID and is git-ignored. Synth never guesses an ID: with no map, or a map without one of the VPC's AZ names, it fails asking for preflight; with no supported AZ it fails naming the VPC's AZ IDs, the supported ones, `availabilityZones` and `agentcoreNetworkMode=public`. The Runtime gets exactly the private subnets whose AZ ID is supported; the VPC and its subnets are unchanged (`owlbank_infra/azs.py`).

Secrets are never context: their values go into Secrets Manager only (see "Twilio secrets: the manual step"). Synth fails on any context key that is not in the known list, so a secret passed with `-c` is refused.

## Logging and saved queries

Every Lambda the stacks create (the Compute stack's functions and the admin API) logs in JSON (`LoggingFormat.JSON`) with the level from `logLevel`; the app's own fields (`event`, `component`, `call_sid`, `request_id`, `trace_id`, ...) appear as top-level keys next to the runtime's `timestamp`, `level`, `message` and `requestId`. The log groups stay explicit and CMK-encrypted.

`OwlBankBridge` also creates saved CloudWatch Logs Insights queries (`AWS::Logs::QueryDefinition`), over the six core Lambda groups and `/owlbank/ecs/tac-bridge`: `OwlBank/Trace a call by call SID` (parameter `{{call_sid}}`, supply it in double quotes: ``$`OwlBank/Trace a call by call SID`(call_sid = "CA...")``), `OwlBank/Errors by component`, `OwlBank/Slowest invocations and dependency calls`, `OwlBank/Auth failures` and `OwlBank/Escalations by reason`. The texts live in `owlbank_infra/observability.py` (`SAVED_QUERIES`). With `callObservability=on` it adds `OwlBank/Call timeline` (parameter `{{session_id}}`, the CallSid in double quotes), over `/owlbank/traces/bridge` and `aws/spans`; `scripts/call_timeline.py` runs it and prints the gaps between spans.

## Outputs (contract with `scripts/`)

- `OwlBankData`: `TableCustomers`, `TableTokens`, `TableCalls`, `TableSegments`, `TablePolicy`, `TableCatalog`, `TableRisk`, `SecretTwilioApiKey`, `SecretTwilioAuthToken`, `SecretBasicAuth`, `SecretContextApiKey` (only with `contextApiRestrictedKey=on`), and `SeedOwnedNumbers` (dev/test).
- `OwlBankApi`: `ApiDomain` (the host only) always. With `domainName`: the custom host and `ApiDomainTarget`. Without: the `execute-api` host and `ApiStage` (`v1`, the first path segment of the webhook URLs; `twilio_setup.py` adds it).
- `OwlBankBridge` (`fargate`): `RelayDomain` (the CloudFront domain, or `relay.<domain>`), and `AlbDnsName` with `domainName` only. No `BridgeHosting` output: scripts treat a missing one as `fargate`.
- `OwlBankBridge` (`agentcore`): `BridgeHosting` (`agentcore`), `RuntimeArn`, `RuntimeId`, `RuntimeLogGroup` (read by `scripts/bench/call_latency.py`), `PresignRoleArn`, `AgentcoreNetworkMode`, `OrchestratorCallbackPath` (`/voice/orchestrator`, read by `twilio_setup.py`). No `RelayDomain`.
- `OwlBankBridgeImage`: `RepositoryUri` (read by `push_bridge_image.py --outputs`), `RepositoryArn`, `RepositoryName`.
- `OwlBankAdmin`: `ConsoleUrl` (open this), `InternalApiEndpoint` (`<ConsoleUrl>api`, same origin; the console's own API, not the console: open `ConsoleUrl`), `UserPoolId`, `UserPoolClientId`, `ManagedLoginDomain`, `AuditTableName`, `SiteBucketName`.

## The admin console (`OwlBankAdmin`)

**Deploy order.** After `OwlBankData` (it reads the policy and catalog tables and the CMK by cross-stack reference) and `OwlBankApi` (which manages the account-level API Gateway CloudWatch role the admin stage logs with only when preflight or `manageApiGatewayAccountRole` says so; see "Context parameters"); `app_builder` declares both. The tables must be seeded ("First deploy", step 9) or the console's API answers 503 `not_seeded`. Group 3 of "First deploy" already deploys the console in `dev` and `test`; this command deploys it alone. From `infra`, with the flags written inline (the context rule):
```
npx aws-cdk@2 deploy OwlBankAdmin --exclusively \
  -c accountId=$(aws sts get-caller-identity --query Account --output text --profile <profile>) \
  -c adminEmail=<email> \
  -c twilioPhoneNumber=+1... \
  <the hosting context> \
  --outputs-file cdk-outputs-admin.json
```
`--exclusively` deploys only `OwlBankAdmin`, but synth still builds every stack, so pass the same `-c` values as the live stacks, the hosting context included (on `agentcore`, `-c bridgeHosting=agentcore -c bridgeImageDigest=sha256:<current digest>`; on Fargate, nothing). Use an outputs file of its own: `--outputs-file` writes only the stacks in that deploy, and the seed reads `cdk-outputs.json`. The first deploy of `OwlBankAdmin` creates IAM roles, so it needs a role that can change IAM policies. Pass `-c adminEmail=<email>` on the deploy that first creates `OwlBankAdmin` (it creates the first user). The user resource is retained, so a later deploy without it leaves the user in place (remove users in the console). Use the same value if you pass it again; a different value creates a second admin.

**First sign-in.** Cognito emails the first user (an `admin`) a temporary password, valid 3 days. Open the `ConsoleUrl` output: it goes straight to the managed login page. Sign in with the email and the temporary password, and set a new one (12+ characters, all classes). At `stage=prod` the pool also requires TOTP MFA. More users are added from the console's Users view (admins only); each gets the same email. Without `adminEmail` no user exists: redeploy with `-c adminEmail=...` (no other way to create the first user is provided).

**How it fits together.** `/` and the static files come from the private site bucket; `/api/*` goes to the admin REST API's regional endpoint with origin path `/v1`, so `/api/tools` is the API resource `/api/tools` (the handler strips `/api`). That behavior has caching off in effect (the cache policy keys on `Authorization` so CloudFront forwards it, max TTL 1 s, and the API sends `no-store`), forwards `Content-Type` and the query string, never cookies. CloudFront adds `X-Origin-Verify` from the generated secret `owlbank/<stage>/admin/origin-verify` (a dynamic reference, never in the template), and the API's web ACL blocks any request whose header doesn't match (`OriginVerifyHeaderRequired`), so the `execute-api` URL is unusable directly. The site's `config.js` (pool, client, login domain, redirect URI, API base `/api`, and the stage, which the sidebar shows as a badge: amber for `dev` and `test`, red for `prod`) is generated at deploy and uploaded with the files by `SiteDeployment`, which also invalidates the distribution. Tokens stay in the page's memory; a reload signs in again through Cognito's session.

**Two deployments for the site.** `SiteDeployment` uploads `src/admin_console/` without `tests/`, `package.json`, `*.md` and `fonts/*.woff2` (`SITE_EXCLUDE`); the handler sets each file's type from its extension (`.svg` is `image/svg+xml`, `fonts/OFL.txt` is `text/plain`). `FontDeployment` uploads `fonts/*.woff2` to `fonts/` with `Content-Type: font/woff2` (the handler's MIME table may not know `.woff2`) and `Cache-Control: public, max-age=31536000, immutable`, which is safe because the file name carries the version (`Inter-4.1-latin-var.woff2`). Both prune, and neither deletes the other's files: `SiteDeployment` excludes `fonts/*.woff2` from its prune too, and `FontDeployment` prunes only under `fonts/` and skips `*.txt`. Both share CDK's one handler, log group and memory. The site WAF's static-file rule (`SITE_FILES`) allows `.woff2` alongside `html`, `js`, `css`, `svg`, `png`, `ico` and `txt`. The CSP is unchanged: the font, the icon sprite (`icons.svg`) and the owl mark (`owl.svg`) all come from the console's own origin.

**The font.** Inter 4.1 (rsms/inter), one variable WOFF2 instanced to weights 400 to 700 and subset to Latin-1 plus common punctuation (Spanish included), about 28 KB. Its license, the SIL Open Font License 1.1, ships next to it as `fonts/OFL.txt` and is served with the site. Where it came from, the checksums and the commands that reproduce it byte for byte are in `src/admin_console/fonts/README.md` (not deployed). If the font fails to load, the console uses the system sans-serif (`font-display: swap`).

**Sign-in behavior.** A signed-out visitor goes straight to the managed login page, with no page of the console's own in between, and comes back to the view they asked for (the hash route travels in the PKCE record in `sessionStorage`, checked by `safeHash` both ways). The console never redirects by itself after a failure:
- a sign-in error (an `error` in the callback, a state mismatch, a failed token exchange, an unreachable login service, or a browser that blocks `sessionStorage`) shows an error page with the reason, the code and **Try again**;
- a loop guard (`owlbank-admin-signin-guard` in `sessionStorage`) counts automatic redirects not followed by a successful sign-in; the third within 120 s is refused and shows "Sign-in didn't complete". A successful sign-in or Try again resets it;
- a session that ends mid-use (the refresh fails) shows "Your session has ended" with **Sign in again**, so unsaved edits aren't thrown away and a 401 can't loop.

Sign-out revokes the refresh token and ends the Cognito session, so the next visit shows the login form rather than signing the user straight back in.

**What to check on the first deploy** (the parts synth can't prove):
- The `/api/*` origin header and the WAF rule resolve the dynamic reference: `GET <ConsoleUrl>api/tools` without a token is API Gateway's 401 (it got through the WAF), and `GET https://<api-id>.execute-api.us-east-1.amazonaws.com/v1/api/tools` is the WAF's 403.
- CloudFront forwards `Authorization`: signed in, the Tools view loads.
- Managed login: sign-in, token exchange, refresh after an hour and sign-out all work.
- The site WAF (count mode in dev) logs no would-block for the console's own requests; read its log group `aws-waf-logs-owlbank-<stage>-admin-site` before switching `wafManagedRuleMode` to `block`.
- Users: creating a user sends the invitation email; a viewer gets 403 on a save.
- The site's types: `curl -I` on `<ConsoleUrl>fonts/Inter-4.1-latin-var.woff2` gives `font/woff2` and `immutable`, on `icons.svg` `image/svg+xml`, on `fonts/OFL.txt` `text/plain`, and on `theme.js` a JavaScript type; each carries the same CSP header.
- After a later deploy that changes the site's files (the main deployment then prunes), `fonts/Inter-4.1-latin-var.woff2` and `fonts/OFL.txt` are still served.

**Rotating the origin-verify secret.** Write a new version of `owlbank/<stage>/admin/origin-verify`, then deploy `OwlBankAdmin -c adminOriginVerifySecretVersion=<version id>`: the distribution and the web ACL change in one update (a few minutes of 403s while CloudFront propagates).

**Removing it.** `npx aws-cdk@2 destroy OwlBankAdmin` removes the console without touching calls; in `dev` and `test` the pool, audit table, bucket and secret go with it (in `prod` they are retained).

## cdk-nag

AwsSolutions runs on every synth, and a finding without an acknowledgement fails synth. IAM5 wildcards are avoided with explicit grants (`owlbank_infra/grants.py`) rather than suppressed. These acknowledgements remain, each with its reason in the code:

| Rule | Where | Why |
|---|---|---|
| APIG4, COG4 | `POST /voice/*` | Twilio can't send SigV4, and a REST authorizer can't see the signed body. The handler checks `X-Twilio-Signature` and Basic credentials first, behind WAF and throttling |
| COG4 | `GET /context/*` | Flex users aren't Cognito users. The Flex token authorizer is used instead |
| APIG4, COG4 | `OPTIONS /context/*` | A CORS preflight can't carry the token. It returns no data |
| IAM4 | API Gateway's CloudWatch role (only when the stack manages it) | The AWS-documented managed policy for API Gateway account logging |
| IAM5 `Resource::*` | Lambda roles | X-Ray `PutTraceSegments` and `PutTelemetryRecords` have no resource-level permissions. On the front door also `comprehend:DetectPiiEntities` (the PII redactor), which has none either |
| IAM5 `Resource::*` | Bridge task role | `comprehend:DetectPiiEntities` has no resource-level permissions; on Fargate neither has `elasticloadbalancing:DescribeTargetHealth` (the healthy-peer check before a planned-stop hand-over) |
| IAM5 `bedrock:*::foundation-model/<model>` | Front door role and bridge task role | One specific model in any Region, only through the deployment's geography inference profile (`bedrock:InferenceProfileArn` condition). The profile picks the Region; direct invocation stays denied everywhere |
| IAM5 `Resource::*` | ECS execution role | `ecr:GetAuthorizationToken` has no resource-level permissions |
| IAM5 log-stream `:*` | Lambda roles | Log streams under the function's own log group are named at runtime |
| L1 | Lambdas | Python 3.12 is pinned |
| SMG4 | Secrets | Twilio credentials are rotated in Twilio, then written by the script. The generated origin-verify header secret is rotated by a new version plus `originVerifySecretVersion`, because the distribution and the ALB rule must change together |
| ECS2 | Task definition | The environment holds only non-secret configuration. Credentials are `secrets` |
| AwsSolutions-EC23 | ALB security group (custom-domain mode) | 443 has to be open: Twilio uses dynamic IPs, and the solution does not use Twilio Static Proxy |
| CFR1 | Distribution (CloudFront mode) | No geo restriction: Twilio connects from its own regions, not the caller's country, so an allow-list risks blocking Twilio. The CloudFront web ACL, the Twilio signature and the nonce protect the endpoint |
| CFR3 | Distribution (CloudFront mode) | Standard logging needs an ACL-enabled S3 bucket, which this solution does not use (no S3 ACLs). The web ACL logs every request (redacted) to a CMK-encrypted log group, and the ALB writes access logs |
| CFR4 | Distribution (CloudFront mode) | The default `*.cloudfront.net` certificate fixes the minimum TLS version (TLSv1); a stricter policy needs a custom domain. The trade-off of the CloudFront mode |
| AwsSolutions-S1 | ALB log bucket | It is the log bucket |

No Allow statement anywhere has a `*` principal, `NotPrincipal` or `NotAction` (`infra/tests/test_aws_defaults.py`). A **Deny** with `*` is allowed only if it is on the test's named allow-list, since a Deny for everyone can only be written with `*` and grants nothing:

- The TLS-only Deny (`aws:SecureTransport=false`) on the ALB log bucket and the alarm topic.
- The token key's crypto Deny (`ArnNotEquals aws:PrincipalArn` the three sealing roles), on that key only.

The tests also fail on a policy hidden in a JSON string, a Lambda permission without `SourceArn`, any bucket other than the ALB log bucket, a bucket-policy Allow to anything but the log-delivery principals, a new policy-bearing resource type, and a `Resource: "*"` statement with an action that has resource-level permissions.

The ALB log bucket's log-delivery statements carry `aws:SourceAccount`, except the one for the regional ELB account (the account ID is in AWS's "Enable access logs" documentation for your Region), a cross-account principal that sends no source account; it is limited to `s3:PutObject` under `alb/AWSLogs/<account>/`.

## Twilio secrets: the manual step

Three secrets (and a fourth for the Context API's restricted key), all in Secrets Manager under the customer-managed key, created by `OwlBankData`:

| Secret | Created and filled by | Read by |
|---|---|---|
| `owlbank/twilio/basic-auth` | CDK creates it; **Secrets Manager generates** `{"user": "owlbank", "password": "<48 hex>"}` at first deploy (user = context `basicAuthUser`). No one sets or sees it | Front door (checking incoming webhooks; 60 s cache, and a failed check forces one re-read); `twilio_setup.py --phase post`, which puts it in the webhook URLs. Not the bridge. Optionally holds the previous password during a rotation overlap (below) |
| `owlbank/twilio/api-key` | CDK creates a placeholder; **you write** the value after the Data stack | Front door, `auth_service` and `flex_authorizer` (300 s cache; Flex token validation needs a Standard key); `recap_writer`, and `conversation_sweep` (Flex only); the bridge (at start); `context_api` only with `contextApiRestrictedKey=off`; `twilio_setup.py`, `memory_history.py`, `web_activity.py` |
| `owlbank/twilio/auth-token` | CDK creates a placeholder; **you write** the value after the Data stack | Front door (checking `X-Twilio-Signature`; 300 s cache); the bridge (at start: signature checks on `/webhook`) |
| `owlbank/twilio/context-api-key` | Created empty by `OwlBankData` when `contextApiRestrictedKey=on` (the default); `twilio_setup.py --phase pre` writes a Twilio Restricted key into it | `context_api` only (300 s cache) |

**Where the values come from (Twilio Console).** Create a **Standard API key** under Account, API keys & tokens; the Console shows the key SID (`SK` + 32 hex) and its secret once. The `account_sid` is the SID of the account the blueprint runs in (`AC` + 32 hex; use a dedicated subaccount, see the production guide). The **Auth Token** is on the same page, under the account's live credentials. **A Standard key can't read the Accounts resource or create keys** (the Accounts read fails with error 70004), so `twilio_setup.py` reads the Auth Token secret for those two requests (in every phase) and uses the key for the rest; the front door's warm-up reads a resource a Standard key can read.

**JSON shapes** (`src/owlbank/secret_schema.py` is the one definition; `check_secrets.py` checks it):

```json
{"account_sid": "AC<32 hex>", "api_key": "SK<32 hex>", "api_secret": "<32 letters or digits>"}
```

for `owlbank/twilio/api-key`, and

```json
{"auth_token": "<32 hex>"}
```

for `owlbank/twilio/auth-token`.

**Three ways to write them.**

1. **Console.** Secrets Manager, Secrets, the secret, Retrieve secret value, Edit, Plaintext: paste the JSON, Save.
2. **CLI, from a file** (never inline: a value on the command line lands in shell history and in the process list). Create the file with `umask 077`, in an editor, then delete it:

   ```bash
   aws secretsmanager put-secret-value --secret-id owlbank/twilio/auth-token \
     --secret-string file://auth-token.json --profile <profile>
   ```

3. **`scripts/populate_secrets.py`** (optional helper that validates before it writes and refuses a secret that is not under the customer-managed key). Dry run is the default; `--apply` writes. Run it from the repository root. With no other option it asks for each value with no echo (`getpass`); `--only twilio_api_key` or `--only twilio_auth_token` (repeatable) asks for one. `--from-file PATH` reads `{"twilio_api_key": {...}, "twilio_auth_token": {...}}` instead and refuses a file that is readable by group or others (`chmod 600`); a missing entry is skipped. Neither mode prints a value.

   The prompting form reads from the terminal, so run each command on its own, not pasted together with the next. Dry run, then write:

   ```bash
   uv run python scripts/populate_secrets.py --cdk-outputs infra/cdk-outputs.json
   ```

   ```bash
   uv run python scripts/populate_secrets.py --cdk-outputs infra/cdk-outputs.json --apply
   ```

   The file form asks for nothing, so its two commands can go in one block (replace `twilio-secrets.json` with your file):

   ```bash
   uv run python scripts/populate_secrets.py --cdk-outputs infra/cdk-outputs.json --from-file twilio-secrets.json
   uv run python scripts/populate_secrets.py --cdk-outputs infra/cdk-outputs.json --from-file twilio-secrets.json --apply
   ```

Then check the secrets:

```bash
uv run python scripts/check_secrets.py --cdk-outputs infra/cdk-outputs.json
```

The check is read-only; for each secret it reports set or placeholder, well formed or the field at fault, and the key type; exit 0 only if every secret it checks passes (a `PENDING` `context_api_key` is allowed unless `--strict`). It never prints a value.

**Your own pipeline** (for example a vault sync) may write the two Twilio secrets instead. Its role needs `secretsmanager:PutSecretValue` on those two ARNs, and `kms:GenerateDataKey` and `kms:Decrypt` on the stack's CMK with the condition `kms:ViaService` = `secretsmanager.<region>.amazonaws.com`. Secrets Manager calls `GenerateDataKey` on the caller's behalf for every new value, and `Decrypt` when a `PutSecretValue` repeats an existing version (a retry with the same client request token), to check that the value is the same. It never calls `kms:Encrypt` for `PutSecretValue`, so don't grant it ("Secret encryption and decryption" in the Secrets Manager User Guide). Keep writers to that list: CloudTrail records every `PutSecretValue` (and `GetSecretValue`) with the caller, so a change is attributable.

**When a new value takes effect.** The Lambdas read at runtime through `owlbank.secrets` and cache for 300 s, so a new value is in use at most 300 s after the write. The bridge reads only at start: on Fargate ECS injects the two Twilio secrets into the task as task-definition `secrets` when the task starts, so running tasks keep the old values until they are replaced; on `bridgeHosting=agentcore` each call's Runtime session reads them by ARN when it starts, so new calls get the new values and calls already in progress keep the old ones.

To replace the Fargate bridge's tasks with ones that read the current values (rolling: the new task starts and passes its health check before the old one drains; if the new task can't start with the new value, the circuit breaker rolls back and the old task keeps serving), run the commands below in order. Replace `<profile>` with your AWS CLI profile, and `<cluster>` and `<service>` with the names the first two commands print:

```bash
aws ecs list-clusters --profile <profile>
aws ecs list-services --cluster <cluster> --profile <profile>
```

```bash
aws ecs update-service --cluster <cluster> --service <service> --force-new-deployment --profile <profile>
aws ecs wait services-stable --cluster <cluster> --services <service> --profile <profile>
```

On `agentcore` there is nothing to restart: wait until the calls that started before the write have ended.

**Rotation.** Managed Secrets Manager rotation doesn't cover third-party keys, so these are manual. Do them in a quiet period.

1. *Twilio API key.* Create a new key in Twilio, write it (the first command below, or any way above), run the check (the second), force a new deployment of the bridge service (above) and wait until it is stable, make a test call, and only then, at least 300 s after the write, revoke the old key in Twilio. Revoking earlier breaks the running bridge task and the Lambdas' cached copy.

    ```bash
    uv run python scripts/populate_secrets.py --cdk-outputs infra/cdk-outputs.json --only twilio_api_key --apply
    uv run python scripts/check_secrets.py --cdk-outputs infra/cdk-outputs.json
    ```

   The first command asks for the key's values with no echo, so run the two commands one at a time.
2. *Auth Token.* In Twilio, create a secondary token and promote it (the secondary-token flow), then at once write the new token the same way and force a new deployment of the bridge service. Twilio signs with the new token from the promotion, so signature checks fail until the write reaches the front door (up to the 300 s cache) and the new bridge task is in service. Do the steps back to back.
3. *Basic auth* (no downtime). The front door accepts the current password and, for an overlap after a rotation, the previous one; the Twilio signature check then uses the password that matched, because Twilio signed the URL it held. Order matters:
   1. Write a new generated password. It keeps the user and keeps the old password as the previous one for `--overlap-hours` (default 8: 2 to apply, 4 for the longest call, 2 margin), counted from the write. It prints the deadline by which step 3 must run. Neither password is echoed.

      ```bash
      uv run python scripts/populate_secrets.py --cdk-outputs infra/cdk-outputs.json --new-basic-password --apply
      ```

   2. Wait 60 s (the secret's cache lifetime). A callback that reaches an instance whose cache predates the write can be refused for at most that long.
   3. Point the webhooks at the new password. Replace `AC...` with your Account SID and `<twilio-number>` with the number. The number's webhooks, the Orchestrator callbacks and, with Flex, the TaskRouter callbacks carry the new password. Twilio keeps sending the old one until then, and TwiML already returned to a call in progress carries it.

      ```bash
      uv run python scripts/twilio_setup.py --phase post --account-sid AC... --phone-number <twilio-number> --cdk-outputs infra/cdk-outputs.json --apply
      ```

      With Flex, add `--with-flex --taskrouter-events` to this command: otherwise TaskRouter's event callback URL keeps the old password and the events are refused after the overlap.
   4. Optional: end the overlap early (the previous password stays accepted for up to 60 s more):

      ```bash
      uv run python scripts/populate_secrets.py --cdk-outputs infra/cdk-outputs.json --clear-previous-basic-password --apply
      ```

      The `twilio_basic_previous_accepted` log line (call-keyed, no password) shows when it is no longer in use; `check_secrets.py` reports an active previous password and its deadline.
   **Don't rotate twice inside one overlap.** The script warns but doesn't stop you: the second rotation drops the oldest password (at most two are ever accepted), so calls started before the first rotation can then lose callbacks. Finish `post --apply` first, or wait for the overlap to end. The bridge doesn't read this secret, so no bridge deployment is needed. Rotate after a screenshot or screen share that showed a webhook URL.

## First deploy

Run every `cdk` command with a deploy role: CDK deploy needs `iam:PassRole` on the CloudFormation execution role, and creating the IAM roles needs more than a power-user role. The order matters, and the reasons are in the paragraph that follows. The flags follow the context rule ("Conventions"). Step 7 has a Twilio-side prerequisite (the AI/ML Features Addendum); the root README lists the prerequisites under [Set up your Twilio account](../README.md#set-up-your-twilio-account).

**Why this order.** The bridge container calls Twilio at startup, so it needs real secret values (a task whose secret is still the generated placeholder cannot start: the JSON key is missing, the service rolls back, and the deploy fails) and the Twilio Conversation Configuration ID (`TWILIO_CONVERSATION_CONFIGURATION_ID`). But the webhooks need the API and relay domains, which exist only after the deploy. So Twilio setup is split (`twilio_setup.py --phase pre|post`) around the deploy, and the secrets are written after `OwlBankData` and before every stack that reads them. Phase pre needs the Twilio API key, so it runs after the secrets are written.

1. **AWS credentials.** Sign in the way your organization does (an assumed role, an IAM Identity Center profile or credentials in the environment), then verify. Every later command uses these credentials.

    ```bash
    aws sts get-caller-identity
    ```
2. **Context.** This step runs no command; the flags go into the commands of steps 5 and 10. Make the first deploy without `bridgeMaxTasks` (and with `bridgeDesiredCount` at `1`, or `0` before the secrets exist): the autoscaling flag is added later, once calls work. Pass the account on the command line, never in a file: `-c accountId=$(aws sts get-caller-identity --query Account --output text)`. In `infra/cdk.json` set `region` (`us-east-1` without a domain); leave `modelIds` unset unless preflight says otherwise (`cdk.json` has none; step 3); `stage` is `dev` there. Keep phone numbers out of repository files and pass the Twilio number (E.164) on every deploy that includes `OwlBankBridge`: `-c twilioPhoneNumber=+1...`. Without it, on Fargate the bridge's tasks fail at start-up (`KeyError: 'TWILIO_PHONE_NUMBER'`) and the ECS circuit breaker rolls the deploy back (running tasks keep serving); with `bridgeHosting=agentcore` synth fails. Leave `bridgeDesiredCount` at `1`. Custom-domain mode only: also `domainName` and `certificateArn` (ACM, in the region). Leave `wafManagedRuleMode` unset (`count` in `dev`). To set the first console user, add `-c adminEmail=<email>` (optional; used in step 10; pass the same value every time, or leave it out once the first user exists). **If an organization SCP denies `s3:PutBucketPublicAccessBlock`** (the bootstrap in step 5 fails with AccessDenied on that action), `-c s3PublicAccessBlockMode=account` is required on every deploy, and step 5's bootstrap needs `--public-access-block-configuration false` (see the row in "Context parameters"); leave both out otherwise. Context flags are not remembered between deploys: every `cdk` command in this guide carries the full set (`accountId`, `twilioPhoneNumber` where `OwlBankBridge` is in the deploy, `adminEmail`, `s3PublicAccessBlockMode`, and any other `-c` you use).
3. **Preflight (read-only AWS calls).** Replace `<profile>` with your AWS CLI profile and `<ceiling>` with the `slotModeCeiling` you deploy (`assisted` by default):

    ```bash
    (cd infra && uv run python scripts/preflight.py --profile <profile> --stage dev --slot-mode-ceiling <ceiling>)
    ```

    Model access must be on first: Console, **Bedrock**, **Model access** (Anthropic models ask once for a use-case form) for Claude Haiku 5.5, Claude Haiku 4.5 and Claude Sonnet 5.5, the default list, and the resolver's `us.anthropic.claude-haiku-5-5`; the preflight sends a one-token test request to each. If it prints `deploy with: -c modelIds=[...]` and the list differs from the default, add `"modelIds"` to `infra/cdk.json` or pass it on every Bridge and Compute deploy. It checks:
   - account-level S3 Block Public Access (a FAIL here, like the CloudTrail WARN below, concerns a setting that may belong to someone else: ask the account owner and do not change account-wide settings in a shared account; `s3PublicAccessBlockMode=account` is for an SCP that denies the per-bucket setting and relies on this account-level one);
   - the inference profile's Regions and model access;
   - Bedrock model-invocation logging (FAIL if it delivers text in the deployment Region, whose setting applies wherever the `us.` profile runs the call; only a WARN with `--slot-mode-ceiling deterministic`, or with `--accept-text-logging` in dev or test);
   - the API Gateway logging role (`GetAccount`, `ListRoles`): classifies the Region's role as `none`, `owlbank` or `other`, prints whether `OwlBankApi` manages it (`manageApiGatewayAccountRole=true` or `false`) and caches `{existing, manage}` in `infra/cdk.context.json` under `owlbank:apigw-account-role:<account>:<region>`. It rewrites the entry on every run, `--post-deploy` included, and synth reads it there, so `--region` must match `region` in `cdk.json`. For a reused (`other`) role it checks that the push-to-CloudWatch policy is attached or an inline policy allows `logs:CreateLogStream` and `logs:PutLogEvents`; under PowerUser the policy reads are denied, so that check WARNs. No line prints the role's name or ARN. A failing `GetAccount` WARNs, caches nothing and removes any decision an earlier run cached, so synth fails until preflight succeeds or you pass the flag on every `OwlBankApi` deploy (`false` only for an account that already has a working role);
   - a CloudTrail trail that logs management write events in the Region (WARN in `dev` and `test`, FAIL at `--stage prod`; the logging alarm needs it);
   - in CloudFront mode, that `cloudFrontOriginPrefixListId` is this Region's `com.amazonaws.global.cloudfront.origin-facing` list (`--prefix-list-id` if you changed the key, or `--no-prefix-list` in the custom-domain mode);
   - from the repository files only, that every model in the list to deploy has a validated system prompt in each catalog language (`data/prompt_validation.json`; pass `--model-params` as you deploy; prompt caching is not a validated parameter);
   - from the repository files only (the "Agent prompt texts" preflight check), that no published `agent.*` text breaks the placeholder allow-list (`agent.system.*`, the web-activity blocks and the unverified caller context have none; `agent.caller_context` has exactly `{firstName}`, `{memory}`, `{profile}`) and that every catalog language has both caller-context frames (the seed refuses the same).

   It prints the fix command for anything that fails.
4. **Build the Lambda layer and set up a container client.** Build the layer:

    ```bash
    (cd infra && uv run python scripts/build_lambda_deps.py)
    ```

    It worked when this directory exists (without it the layer ships empty and the Lambdas fail at run time importing `twilio`):

    ```bash
    ls -d infra/build/lambda-deps/python/twilio
    ```

    The CDK deploy builds the bridge image (step 10) with a container client. This guide uses Finch on macOS (AWS's open-source container client); elsewhere Docker works, with `CDK_DOCKER` unset. For Finch, install it once:

    ```bash
    brew install finch
    finch vm init
    ```

    Then in the shell that runs `cdk deploy`, set the variable (step 10 does it too). Only if the build can't find the engine, also set `DOCKER_HOST`:

    ```bash
    export CDK_DOCKER=finch
    export DOCKER_HOST=unix:///Applications/Finch/lima/data/finch/sock/finch.sock
    ```

    Everything here is arm64 (Fargate, the Lambdas and an Apple Silicon Mac), so on an arm64 build host no emulation is involved. The bridge image is `linux/arm64`: on an Intel Mac or x86 Linux use Docker with buildx and install the emulation once with `docker run --privileged --rm tonistiigi/binfmt --install arm64`; the build is then slower. A local build works, from the repository root:

    ```bash
    finch build --platform linux/arm64 -f src/tac_bridge/Dockerfile -t owlbank-tac-bridge:local .
    ```
5. **Bootstrap and deploy the Data stack first.**
   - **5a. Bootstrap.** Replace `<region>` with `us-east-1`, unless you set `domainName` (then the Region in `infra/cdk.json`, as in step 2). `npx` asks once to install the CLI package: answer `y`.

     ```bash
     (cd infra && npx aws-cdk@2 bootstrap aws://$(aws sts get-caller-identity --query Account --output text)/<region> -c twilioOutputs=)
     ```

     If the SCP case in step 2 applies (an organization SCP denies `s3:PutBucketPublicAccessBlock`), add `-c s3PublicAccessBlockMode=account --public-access-block-configuration false` to the command: the bootstrap bucket's own Block Public Access property would otherwise fail to create. If a failed bootstrap left the `CDKToolkit` stack in `ROLLBACK_COMPLETE`, delete that stack in CloudFormation (it holds nothing yet) and run the bootstrap again.
   - **5b. Deploy the Data stack.** Add `-c s3PublicAccessBlockMode=account` in the SCP case. The command also stops at a `(y/n)` approval prompt.

     ```bash
     (cd infra && npx aws-cdk@2 deploy OwlBankData -c "accountId=$(aws sts get-caller-identity --query Account --output text)" -c twilioOutputs= --outputs-file cdk-outputs.json)
     ```

     This creates the CMK, the tables and the secrets, and nothing that reads them: `basic_auth` is generated by Secrets Manager (user `owlbank`, or `basicAuthUser`; a 48-character hex password no one sets or sees), and the two Twilio secrets hold a placeholder until step 6. The Data stack uses nothing from `twilioOutputs` until the recap writer turns on (step 10, once the file holds the Memory store), but synth builds the whole app and loads that file first, and `cdk.json` names `twilio.context.json`, which phase pre (step 7) writes: on a fresh clone the bootstrap and the deploy fail with `twilioOutputs file not found`. `-c twilioOutputs=` (empty) loads no file for the command: pass it on every bootstrap and on this deploy, drop it once the file exists, and don't pass it from step 8 on. The Data stack's token key policy changes at step 10, when the recap writer turns on; that is expected.
6. **Write the two Twilio secrets, then check them** (see "Twilio secrets: the manual step" above for where each value comes from, the JSON shapes and the other ways to write them). Dry run, then `--apply`; the script prompts for each of the four values with no echo, in this order: Account SID, API key SID, API key secret, Auth Token (the prompts read `twilio_api_key account_sid:`, `twilio_api_key api_key:`, `twilio_api_key api_secret:` and `twilio_auth_token auth_token:`), also in the dry run, which validates their format and writes nothing. Because the commands read from the terminal, run each one on its own, not pasted together with the next:

    ```bash
    uv run python scripts/populate_secrets.py --cdk-outputs infra/cdk-outputs.json
    ```

    ```bash
    uv run python scripts/populate_secrets.py --cdk-outputs infra/cdk-outputs.json --apply
    ```

    Then the check:

    ```bash
    uv run python scripts/check_secrets.py --cdk-outputs infra/cdk-outputs.json
    ```

    It must exit 0 (the secrets set, well formed and under the customer-managed key; no value is printed). It lists `context_api_key` as `PENDING`: that key is created by step 7, so this is expected here and doesn't fail the check. Do not go on until it passes.
7. **Twilio setup, phase pre (needs no domain).** Prerequisites:
   - **AI/ML Features Addendum.** The account owner must have accepted Twilio's AI/ML Features Addendum in the Console (Orchestration, Conversation Orchestrator, *Create a Conversation configuration*, tick the checkbox). **Accepting is enough: do not go on to create a configuration in the Console.** The script creates the real one, and one made by hand would carry capture rules that don't suit this flow. Without the acceptance, the Memory Store and Conversation Configuration steps fail with error 20003; wait 1 to 2 minutes after accepting.
   - **No Flex needed.** The default path makes no Flex or TaskRouter call. To add Flex later, see [docs/add-flex.md](../docs/add-flex.md): setup is re-run with `--with-flex` (and `--create-flex` if the account has no Flex yet), and the stacks are redeployed.

   Replace `AC...` with the Account SID of the account the blueprint runs in. Dry run, then the same command with `--apply`. On a main account add `--dedicated-main-account` to both.

   ```bash
   uv run python scripts/twilio_setup.py --phase pre --account-sid AC... --cdk-outputs infra/cdk-outputs.json
   uv run python scripts/twilio_setup.py --phase pre --account-sid AC... --cdk-outputs infra/cdk-outputs.json --apply
   ```

   The script reads the API key from Secrets Manager (phase pre reads both the API key and the Auth Token; the ARNs come from the Data stack's `Secret*` outputs), so steps 5 and 6 come first. It needs no phone number and no domain, and re-running it changes nothing. It:
   - creates (or finds) the Verify service; with `--with-flex` only, also the TaskRouter queues and workflow, and the Flex agent skills (`en`, `es`, `fraud`, `disputes`, added to Flex's `taskrouter_skills`, keeping the existing ones; assigned to no worker);
   - creates the Memory Store and the Conversation Configuration (voice timeouts inactive 15 and closed 30 minutes, since Twilio needs inactive below closed; "on hangup" is `statusTimeouts: null`) **without status callbacks** (the Twilio API makes them optional; phase post sets them in step 13);
   - creates the Context API's Restricted key (TaskRouter `workspaces.tasks/read` and `workspaces.tasks.reservations/list` only) through `POST https://iam.twilio.com/v1/Keys` and writes it straight to `owlbank/twilio/context-api-key`, never printing it. Twilio's Key resource doesn't accept a Standard key, so this one request uses the Auth Token from `owlbank/twilio/auth-token`. A secret that already holds a key is left as it is (`--rotate-restricted-keys` makes a new one and names the old key to delete); `--skip-context-api-key` leaves it out;
   - writes `infra/twilio.context.json` with `verifyServiceSid`, `conversationConfigurationId` and `memoryStoreId` (and `workspaceSid`, `workflowSid` and `queueSids` with `--with-flex`). Flex mode is one thing: the file has both SIDs or neither, and synth fails with a message to re-run setup with `--with-flex` if only one is there.

   **When the `--apply` run finishes, run the strict secrets check:**

   ```bash
   uv run python scripts/check_secrets.py --cdk-outputs infra/cdk-outputs.json --strict
   ```

   It must exit 0 with `context_api_key` now `ok` (with `--strict` a `PENDING` key fails). If you skipped the key with `--skip-context-api-key`, set `contextApiRestrictedKey` to `off`, or run this check without `--strict`.
8. **Point the stacks at the file.** Leave `"twilioOutputs": "twilio.context.json"` in `infra/cdk.json` (the shipped value). Then run the check, with `<ceiling>` the value you chose in step 3 (`assisted` by default; add `--accept-text-logging` if step 3 needed it):

    ```bash
    (cd infra && uv run python scripts/preflight.py --profile <profile> --stage dev --before-bridge --slot-mode-ceiling <ceiling>)
    ```

    It checks that the two Twilio secrets hold a written value and that the generated Basic secret exists with a current version (judged from version stages; no value is read; step 6's `check_secrets.py` checked the values), that `owlbank/twilio/context-api-key` has been written (when that secret exists), and that `twilio.context.json` has the Verify service and Conversation Configuration IDs. Do not go on until it passes.
9. **Seed the policy, prompt catalog and demo customers, before the bridge starts.** The bridge loads the policy table and catalog at startup and exits with `policy table has no meta item` if they are empty, so the ECS service never becomes healthy. The tables exist after step 5, so seed now. `<your-mobile>` is your own mobile number in E.164 form, the phone you call from; `NNNNN` is your own ZIP (without it the demo ZIP is 94105); set `AWS_DEFAULT_REGION` if the profile has none. Dry run, then the same with `--apply`:

    ```bash
    uv run python scripts/seed.py --stage dev --cdk-outputs infra/cdk-outputs.json --developer-phone <your-mobile> --developer-factor zip=NNNNN
    uv run python scripts/seed.py --stage dev --cdk-outputs infra/cdk-outputs.json --developer-phone <your-mobile> --developer-factor zip=NNNNN --apply
    ```

    Re-running is safe, but a plain seed writes the fixtures only if they are absent: to reset the demo customers, or to apply a `--developer-factor` you add later, add `--reseed` (see "What a reseed keeps").
10. **Deploy the other stacks, in three commands.** Preflight decides whether the Api stack manages the account's API Gateway logging role (step 3 caches the decision for synth); the stack never replaces a role that is not OwlBank's, and `destroy` keeps the role. Put the flags in an array once (a plain variable reaches the CDK as one argument and the context is lost), and run all three commands from `infra/` in the same shell. `<twilio-number>` is the Twilio number you bought (E.164, the one you pass to `twilio_setup.py --phone-number`); `<admin-email>` is the address of the console's first user:

    ```bash
    export CDK_DOCKER=finch
    cd infra
    flags=(
      -c "accountId=$(aws sts get-caller-identity --query Account --output text)"
      -c "twilioPhoneNumber=<twilio-number>"
      -c "adminEmail=<admin-email>"
    )
    ```
    Set `CDK_DOCKER=finch` only with Finch (step 4); with Docker leave it unset. If you need any of these (the context rule), add them as extra lines inside the parentheses: `-c s3PublicAccessBlockMode=account` (your organization's SCP denies the per-bucket setting), `-c lambdaProvisionedConcurrency=0` (a low Lambda concurrency quota), `-c adminConsole=false` (then leave `OwlBankAdmin` out of the third command), `-c slotModeCeiling=deterministic` (if step 3 chose it).

    Run `diff` for each group, read what it prints, then `deploy`. Command 1:

    ```bash
    npx aws-cdk@2 diff OwlBankData OwlBankAgent OwlBankNetwork OwlBankBridgeImage --exclusively "${flags[@]}"
    ```

    ```bash
    npx aws-cdk@2 deploy OwlBankData OwlBankAgent OwlBankNetwork OwlBankBridgeImage --exclusively "${flags[@]}" --outputs-file cdk-outputs-1.json
    ```

    Command 2:

    ```bash
    npx aws-cdk@2 diff OwlBankBridge --exclusively "${flags[@]}"
    ```

    ```bash
    npx aws-cdk@2 deploy OwlBankBridge --exclusively "${flags[@]}" --outputs-file cdk-outputs-2.json
    ```

    Command 3:

    ```bash
    npx aws-cdk@2 diff OwlBankCompute OwlBankApi OwlBankAdmin --exclusively "${flags[@]}"
    ```

    ```bash
    npx aws-cdk@2 deploy OwlBankCompute OwlBankApi OwlBankAdmin --exclusively "${flags[@]}" --outputs-file cdk-outputs-3.json
    ```

    Order matters (Compute needs Bridge, Api needs Compute, Admin needs Api), and each `--outputs-file` replaces its file: merge the three into `cdk-outputs.json` (run from `infra/`; the first file keeps step 5's output), then return to the repository root:

    ```bash
    uv run python -c "import json,sys; d={}; [d.update(json.load(open(f))) for f in sys.argv[1:]]; json.dump(d, open('cdk-outputs.json', 'w'), indent=2)" cdk-outputs.json cdk-outputs-1.json cdk-outputs-2.json cdk-outputs-3.json
    cd ..
    ```

    The approval prompt (`Do you wish to deploy these changes? (y/n)`) can scroll away behind the image build output, which makes a command look hung: search the terminal for `(y/n)`.
    In `dev` and `test` in `us-east-1`, the third group includes `OwlBankAdmin` (`adminConsole` defaults to true there): `adminEmail` creates the console's first user (command line only, see "The admin console"); pass `-c adminConsole=false` instead to leave the console out, and then remove `OwlBankAdmin` from the third command. Add every other `-c` flag you use (the context rule). The CDK deploys in dependency order: Network, Agent, BridgeImage, Bridge, Compute, Api, then Admin (Data was deployed in step 5 and is updated again in the first command). The first CloudFront distribution and VPC origin typically take 15 minutes or more. The bridge starts with real secrets and the configuration ID, so `bridgeDesiredCount` stays `1` (`0` is only for deploying the Bridge stack before step 6; see `bridgeDesiredCount`). Custom-domain mode only: point DNS, `voice.<domain>` to `ApiDomainTarget` and `relay.<domain>` to `AlbDnsName`.
11. **Post-deploy checks.** Run both from the repository root, with `<ceiling>` the value you chose in step 3 (`assisted` by default):

    ```bash
    uv run python scripts/check_secrets.py --cdk-outputs infra/cdk-outputs.json --strict
    (cd infra && uv run python scripts/preflight.py --profile <profile> --stage dev --post-deploy --slot-mode-ceiling <ceiling>)
    ```

    The first command is the strict secrets check again (exit 0; it catches a key or permission change. It can't tell whether CloudFormation regenerated the Basic password, since a regenerated one is just as well formed: when `cdk diff` showed a change to the Basic secret's generator, run step 13 after this deploy so Twilio's URLs carry the current value). The preflight checks that every S3 bucket of the `OwlBank*` stacks and of `CDKToolkit` (found through CloudFormation) reads Block Public Access all four on, `BucketOwnerEnforced` and policy not public, and that none of Access Analyzer's ACTIVE findings is on the blueprint's own resources (the resources of its CloudFormation stacks; findings on other resources in a shared account are reported as a note with their count, and `--strict-account` fails on any); it repeats the invocation-logging and CloudTrail checks, so pass the same `--slot-mode-ceiling`. A failure here is a deploy-checklist failure, most of all in `account` mode, where the template doesn't set Block Public Access.
12. **Live resolver check** (after every deploy whose `slotModeCeiling` isn't `deterministic`). Add `--model-id` if you set `resolverModelId`, and `--region` outside `us-east-1`:

    ```bash
    uv run python scripts/check_resolver.py --profile <profile>
    ```

    It makes one untimed warm-up call, then one real Converse call per resolver tool (`resolve_answer`, `resolve_answer_generative`), built by the resolver's own request code with a fixed synthetic `ssn4` reply and the front door's client settings, and prints one line per tool: latency, Bedrock's `latencyMs`, tokens, PASS or FAIL and why. Exit 1 if Bedrock refuses a request (a `ValidationException` on the tool schema, which unit tests can't catch), the reply isn't a valid tool call with the value `7777`, or a call takes longer than `--budget-ms` (default 2500, the resolver budget). Like the bench, it refuses (exit 2) while invocation logging delivers text in the Region; `--accept-text-logging` runs anyway with a warning, **in dev or test only**. Three Bedrock calls (one warm-up); no caller data.
13. **Twilio setup, phase post (the webhooks).** Replace `AC...` with your Account SID and `<twilio-number>` with the number. First the read-only check, which only reads and prints what Twilio holds today (account status, the number's current webhooks with credentials masked, and its voice application, which would override the voice URL):

    ```bash
    uv run python scripts/twilio_setup.py --phase post --account-sid AC... --phone-number <twilio-number> --cdk-outputs infra/cdk-outputs.json --check
    ```

    The dry run makes no Twilio call, so it proves only that the arguments are accepted. Then the same command without `--check` (dry run), then with `--apply` (which prints the number's previous webhooks, credentials masked, before replacing them). On a main account add `--dedicated-main-account` to both.

    ```bash
    uv run python scripts/twilio_setup.py --phase post --account-sid AC... --phone-number <twilio-number> --cdk-outputs infra/cdk-outputs.json
    uv run python scripts/twilio_setup.py --phase post --account-sid AC... --phone-number <twilio-number> --cdk-outputs infra/cdk-outputs.json --apply
    ```

    The script points the number's voice webhook at the API's default URL with the Basic credentials and the stage (`https://<id>.execute-api.<region>.amazonaws.com/v1/voice/incoming`), sets the Conversation Configuration's status callbacks to `https://<RelayDomain>/webhook` (no credentials: that route is signature-only), then reads both back and checks that the configuration is the one in `twilio.context.json`, the one the bridge was deployed with. It merges its result into `infra/twilio.context.json`. No redeploy is needed.
14. **Real calls and first-deploy checks.** Make the three core test calls (balance, a payment with step-up, a request for a person; the script is under "Test call script" below), then sign in to the admin console (`ConsoleUrl`). Without Flex the third call ends after the briefing; nothing is queued. To send escalations to Flex agents instead, follow [docs/add-flex.md](../docs/add-flex.md) (it covers the agent skills, the Flex plugin and the redeploy). Then check what offline tests can't:
    - CloudFront mode: the origin header resolves and the ALB forwards; read the WAF logs in `count` mode and then decide on `wafManagedRuleMode=block`; WebSocket idle time and end-to-end TLS;
    - the model sees the inline tools and no `shell` (the `strands_model_call` and `gateway_tools_dropped` log lines);
    - the Gateway CMK grant (`kms:ViaService=bedrock-agentcore.<region>`) and that AgentCore accepts the CMK;
    - alarm notifications reach the CMK-encrypted topic;
    - WAF can create the log-group resource policy for `aws-waf-logs-*`.

## Deploying `bridgeHosting=agentcore`, and switching back

Run each step against a dev or test account first. Bridge, Compute and Data change IAM roles here (the task role's trust, the presign role, the front door's grants), so they need a role that can change IAM policies (an administrator-level role). Paths: `repo` is the repository root, `infra` is `infra/`.

**Before the first switch on a deployed stack:** the stack must already be deployed on Fargate. Switch in a quiet period: calls in progress during the Bridge and Compute deploys may drop.

**The `-c` values for every command below** (the context rule; none of them is in `cdk.json`, and the account is never stored in a file):

| Value | Why |
|---|---|
| `-c accountId=$(aws sts get-caller-identity --query Account --output text --profile <profile>)` | The target account, read at run time |
| `-c bridgeHosting=agentcore` | The hosting. Leaving it out of a later deploy switches back to Fargate |
| `-c bridgeImageDigest=sha256:<64 hex>` | The image pushed in step 4. Without it, synth of the whole app fails, so it is needed even for a deploy of another stack once `bridgeHosting=agentcore` is passed |
| `-c twilioPhoneNumber=+1...` | Any deploy that includes `OwlBankBridge`, on both hostings (with `bridgeHosting=agentcore` every synth and command needs it): the bridge's TAC configuration needs `TWILIO_PHONE_NUMBER` and the bridge exits at start-up without it. On Fargate the circuit breaker then rolls the deploy back; on `agentcore`, which has no circuit breaker, synth fails without it |
| `-c agentcoreNetworkMode=public` (and at prod `-c agentcoreNetworkModeAck=public-at-prod`), `-c agentcoreIdleTimeoutSeconds=...`, `-c agentcoreSessionQuota=...` | Only if you don't want the defaults |

**Steps.**
1. **AWS credentials.** Sign in the way your organization does (SSO, an assumed role or access keys in the environment), then verify with `aws sts get-caller-identity` (add `--profile <profile>` if you use one). Every later command, and `--profile` where a script takes it, uses these credentials.
2. **Preflight (read-only AWS calls; it writes the AZ map and the API Gateway logging role decision to `infra/cdk.context.json`).** `infra`: `uv run python scripts/preflight.py --profile <profile> --stage dev --agentcore` (add `--agentcore-session-quota <n>` if you set `agentcoreSessionQuota`, and `--availability-zones <a>,<b>` if you set `availabilityZones`). It fails if the Region doesn't offer AgentCore Runtime, prints the active-session and new-session-rate quotas next to the sizing rule ("active sessions >= peak concurrent calls + calls in IVR; new-session rate >= peak call arrivals per second"), warns if `agentcoreSessionQuota` differs, caches the AZ map in `infra/cdk.context.json` and checks the VPC's AZ IDs (VPC mode). A FAIL on the AZs: set `availabilityZones` (replaces the VPC) or use `agentcoreNetworkMode=public`.
3. **The image repository.** `OwlBankBridgeImage` is in the app on both hostings, and group 1 of "First deploy" created it; its outputs are in `infra/cdk-outputs.json`.
4. **Build and push the image.** Commit first: a dirty working tree is refused (the tag is `git-<12-hex commit>` and tags are immutable). `repo`: `export CDK_DOCKER=finch` (the script then uses Finch; `--cli docker|finch` overrides), then `uv run python infra/scripts/push_bridge_image.py --outputs infra/cdk-outputs.json --profile <profile>` (dry run: checks the tree, prints the commands), then the same with `--apply`. It builds `src/tac_bridge/Dockerfile` for `linux/arm64`, pushes it, and prints the digest (`sha256:...`). `--repository-uri <uri>` names the repository instead of `--outputs`.
5. **Bridge, Compute and Api, in one command.** `infra`:
   ```
   npx aws-cdk@2 deploy OwlBankBridge OwlBankCompute OwlBankApi \
     -c accountId=$(aws sts get-caller-identity --query Account --output text --profile <profile>) \
     -c bridgeHosting=agentcore -c bridgeImageDigest=sha256:<digest from step 4> \
     -c twilioPhoneNumber=+1... \
     --profile <profile> --outputs-file cdk-outputs-agentcore.json
   ```
   Review `cdk diff` of each stack first (same `-c` values). The CDK also deploys the stacks they depend on: Data (the `RuntimeLogsCmk` key-policy statement for the Runtime log group), Network (unchanged in VPC mode), Agent and BridgeImage (unchanged). Order: Bridge (the Runtime replaces the ECS service, ALB, CloudFront and WAF), then Compute (the front door's agentcore settings and the new `runtime_warmer`; its new environments read the Runtime ARN from the relay parameter), then Api (`POST /voice/orchestrator`). Compute must be in the same deploy: its running environments keep the old relay value until it is deployed (hazards). Wait until the front door's `live` provisioned concurrency is `READY`.
6. **Twilio setup, phase post again: the status callback.** `repo`: `uv run python scripts/twilio_setup.py --phase post --account-sid AC... --phone-number +1... --cdk-outputs infra/cdk-outputs-agentcore.json` (dry run; the plan shows the sink URL as `https://***:***@host/path`), then `--apply`. With the `BridgeHosting` output `agentcore` it points the Conversation Configuration's status callback at `https://<user>:<password>@<api>/voice/orchestrator` (Basic credentials from the `basic_auth` secret, never printed); the number's voice webhook is unchanged.
7. **Post-deploy check and one test call.** `infra`: `uv run python scripts/preflight.py --profile <profile> --stage dev --post-deploy`, then (ceiling not `deterministic`) the live resolver check ("First deploy", step 12). Then one call (runbook, "AgentCore hosting: investigating a call"): a `relay_minted` with `hosting` `agentcore`, a `runtime_prewarm` `ok`, a `ws_session_start` in the Runtime log group, and a `runtime_session_stopped` `ok` at the end.

**Switching back to Fargate (rollback).** One deploy, then the same script. From VPC mode the Bridge stack can't finish its cleanup for hours (step 2 below), so Compute and Api are deployed without waiting for it:
1. `infra`: `export CDK_DOCKER=finch` (the Fargate image is built by the deploy again), then
   ```
   npx aws-cdk@2 deploy OwlBankBridge OwlBankCompute OwlBankApi \
     -c accountId=$(aws sts get-caller-identity --query Account --output text --profile <profile>) \
     -c twilioPhoneNumber=+1... \
     --profile <profile> --outputs-file cdk-outputs-fargate.json
   ```
   (no `bridgeHosting`, which means `fargate`). The Bridge stack recreates the ECS service, ALB and, in the CloudFront mode, a **new distribution with a new `*.cloudfront.net` domain**, and deletes the Runtime (typically about 10 minutes); the dormant retained resources are reused, so nothing fails on "already exists". Compute drops the warmer and the agentcore settings; Api drops `/voice/orchestrator`.
2. **VPC mode: don't wait for the Bridge cleanup.** The Bridge stack then sits in `UPDATE_COMPLETE_CLEANUP_IN_PROGRESS`: the Runtime's security group can't be deleted while AgentCore's `agentic_ai` network interfaces are attached, and AgentCore can hold them for hours (hazards). The command above deploys Compute and Api only after Bridge finishes, so until then the front door still reads the Runtime ARN and every call fails closed (apology, then a human). As soon as the Bridge's Fargate resources exist (its `RelayDomain` output, or the ECS service), deploy the other two from the assembly that command synthesized, in a second terminal, in this order:
   ```
   npx aws-cdk@2 deploy OwlBankCompute --app cdk.out --exclusively --profile <profile> --outputs-file cdk-outputs-compute.json
   npx aws-cdk@2 deploy OwlBankApi --app cdk.out --exclusively --profile <profile>
   ```
   `--app cdk.out` reuses the synthesized templates, so no `-c` values are needed; don't re-synth in between. `--exclusively` skips the Bridge stack that is still cleaning up. Then wait until the front door's `live` provisioned concurrency is `READY`. The first command writes `cdk-outputs-fargate.json` only when it finishes; until then, rollback step 4 takes `--api-domain` and `--relay-domain` (the Bridge stack's new `RelayDomain` output) as well as `--cdk-outputs infra/cdk-outputs.json`, which still supplies the secret ARNs (`SecretBasicAuth` and the others) that `twilio_setup.py` reads. Don't use the agentcore outputs file for this: its `BridgeHosting` would keep the callback on the sink.
3. **Custom-domain mode only:** point `relay.<domain>` at the new `AlbDnsName`.
4. `repo`: `uv run python scripts/twilio_setup.py --phase post ... --cdk-outputs infra/cdk-outputs-fargate.json` (dry run, then `--apply`): the outputs file of this deploy has no `BridgeHosting`, so the status callback goes back to `https://<RelayDomain>/webhook`; it also carries the Data stack's `Secret*` outputs (Data is deployed as a dependency), which the script needs for the Basic credentials (without them: `--secret basic_auth=<ARN> --secret twilio_api_key=<ARN>`, the ARNs from `infra/cdk-outputs.json`). Don't pass the agentcore outputs file here: its `BridgeHosting` would keep the callback on the sink. Twilio can return the old value for a moment after the update, so the read-back re-reads up to four times, 2 s apart, and compares the URLs percent-decoded (Twilio re-encodes Basic credentials in a URL).
5. One test call: `relay_minted` with `hosting` `fargate`, and the bridge lines in `/owlbank/ecs/tac-bridge`.
6. **Later: delete the orphaned security group.** If CloudFormation gives up on it, the update still completes and the group stays in the account, outside the stack. Once `aws ec2 describe-network-interfaces --filters Name=group-id,Values=<security group id> --profile <profile>` returns none, delete it: `aws ec2 delete-security-group --group-id <security group id> --profile <profile>` Idle interfaces aren't charged meanwhile.

Read what you need from the Runtime log group **before** the rollback: outside `stage=prod` log groups are destroyed with their stack resource, so the switch back deletes `/aws/bedrock-agentcore/runtimes/<RuntimeId>-DEFAULT` (and a switch to `agentcore` deletes `/owlbank/ecs/tac-bridge`). Save `scripts/bench/call_latency.py` results first.

## Deploying a change

What to deploy for each kind of change (all from `infra`, with `CDK_DOCKER=finch`; pass the full flag set, the context rule, and in particular `-c twilioPhoneNumber=+1...` whenever `OwlBankBridge` is in the list or is deployed as a dependency):

| Change | Deploy | Notes |
|---|---|---|
| `data/prompt_catalog.json`, `data/policy.json`, `data/fixtures.json` | No stack: `repo`: `uv run python scripts/seed.py --stage dev --cdk-outputs infra/cdk-outputs.json --developer-phone +1... --developer-factor zip=NNNNN --reseed` (dry run), then `--apply` | Running code picks it up within 60 s (catalog and policy caches). What the reseed keeps and overwrites: "What a reseed keeps" below |
| Masking and silence values only | No stack, no seed: the admin console, or `scripts/masking.py` (runbook, "Tuning latency masking") | Within 60 s, on the next turn |
| API Gateway logging role (`manageApiGatewayAccountRole`) | `OwlBankApi` | Run `preflight.py --region <the cdk.json region>` first: synth reads the decision it caches, and with no cached decision and no flag a real account fails synth with `ApiRoleDecisionError`, which names the key, the command and the flag (run preflight, or pass `-c manageApiGatewayAccountRole=true\|false`). Migration order for a deployment that already has the role: deploy `OwlBankApi` once with `true` (or the cached decision) so the `Retain` policy is in the deployed template; only then is `false` safe. A cached `other` role with `true` fails synth. A cached `none` with `false` fails synth too: let the stack manage the role, or set one in the account and rerun preflight (also rerun it if the `none` predates your first `OwlBankApi` deploy). Pass the same value on every `OwlBankApi` deploy |
| Bridge code (`src/tac_bridge/`) | `OwlBankBridge` | Builds the arm64 image with Finch; a rolling task replacement, typically 3 to 4 minutes, but up to the deregistration delay (5 minutes by default), because each old task waits for its calls to end. A slow deploy is the drain, not a failure |
| The planned-stop path (`bridgestops` table, `bridge_stop_marker`, its rule and alarms) | `OwlBankData` first, then `OwlBankBridge` | Data adds the table and the key statement; Bridge adds the Lambda, rule, queue, alarms, the task's table variable and its read permission. Deploy them in that order (a plain `--all` is fine): a Bridge deploy with no table leaves tasks logging `stop_watch_unavailable` (`ResourceNotFoundException`). A rolling task replacement |
| Bridge autoscaling and task size (`bridgeMaxTasks`, `bridgeScaleCpuTarget`, `bridgeCpu`, `deregistrationDelaySeconds`) | `OwlBankBridge` | Pass the full flag set, including `twilioPhoneNumber`. Removing `bridgeMaxTasks` makes the stack state `bridgeDesiredCount` again. A `bridgeCpu` change is a new task definition, so every task is replaced, each old one waiting up to the drain |
| Lambda code or front-door settings (`acceptSpokenFactors`, `scriptedBargeIn`, `speechTimeout`, `confirmSpeechTimeout`, `keypadTimeout`, `earlyDigits`, `speechLog`, `speechLogRedaction`, `slotDebug`, Lambda memory) | `OwlBankCompute` | Typically about 8 minutes: provisioned concurrency is re-created on the new version. Calls keep working on the old version until it is `READY`. `acceptSpokenFactors` also goes to `OwlBankAdmin` (the console and its audit entry): deploy both with the same value |
| `slotModeCeiling` (and the resolver's `resolverModelId`, Compute only) | `OwlBankCompute OwlBankAdmin`, with the same ceiling | Run `preflight.py --slot-mode-ceiling <value>` first. A change to or from `deterministic` adds or removes the front door role's `SlotResolver` statement: an IAM change, so an administrator-level role. A flow already running keeps its modes, except that a lower ceiling applies at once. Pass a non-default value on every Compute and Admin deploy. After the deploy (ceiling not `deterministic`), run `scripts/check_resolver.py` ("First deploy", step 12) |
| Call observability: `callObservability` and `traceSampleRate` | `OwlBankBridge OwlBankCompute OwlBankApi` (`OwlBankData` too with `tracesEnableTransactionSearch=true`) | Run `build_lambda_deps.py` and `preflight.py` first. Pass the same values on every deploy of these stacks. Turning it off removes the traces group, its key and the alarms in one pass (retained at `stage=prod`). The front door's provisioned concurrency is re-created on the Compute deploy |
| Call observability: `traceContent`, `traceContentRetentionDays`, the alarm ceilings | `OwlBankBridge` | A rolling task replacement. `traceContent` is read by the bridge only. Runbook, "Call observability", for changing it and back |
| Model failover switch (`modelFailover`) | `OwlBankData`, `OwlBankCompute`, `OwlBankBridge` | Adds or removes the poller, the alarms and the table permissions and env (the `modelstats` table stays); a rolling bridge task replacement |
| Agent model settings (`promptCaching`, `modelIds`, `modelParams`, `failoverTest`) | `OwlBankBridge` (and `OwlBankCompute` with model failover on: the poller has the same list) | A rolling task replacement. Pass non-default values on every Bridge deploy (the context rule). The system prompt is catalog text, `agent.system.<model>` for each model and language: a change to a text is a reseed, no deploy. A Bridge deploy that changes the model list or adds prompt keys must be followed at once by a reseed: until the keys are in the table, every AI turn escalates. `preflight.py` checks each entry's prompt in every language against its validation record (`data/prompt_validation.json`) and fails without one; pass it the same `--model-params` you deploy with (prompt caching is not part of a record). Runbook, "Validating a prompt" |
| Voice routes or the API web ACL (`api_stack.py`, `waf.py`) | `OwlBankApi` | After `OwlBankCompute` (it invokes the front door's `live` alias); wait a couple of minutes before a call (hazards) |
| The admin console: site files (`src/admin_console/`), its API (`src/lambdas/admin_api/`), Cognito, its WAFs | `OwlBankAdmin` | Independent of the call path; a deploy never affects calls. `SiteDeployment` and `FontDeployment` upload the site and invalidate the distribution ("The admin console"). `adminEmail` is needed only for the deploy that creates the first user. Use a separate `--outputs-file` |
| Settings read by both the front door and the bridge (`reuseConversation`) | `OwlBankBridge OwlBankCompute` together | See the production guide for the switch order. `reuseConversation=false` is refused with `bridgeHosting=agentcore` |
| Memory trait settings (`memoryTraitGroups`, `webActivityMaxAgeHours`) | `OwlBankBridge OwlBankCompute` together, with the same values | The bridge, the front door and the auth service read them. No IAM change. Pass non-default values on every Bridge and Compute deploy (the context rule) |
| Bridge code on `bridgeHosting=agentcore` | Commit, `push_bridge_image.py --apply`, then `OwlBankBridge` with the new `-c bridgeImageDigest` | Every bridge change (code, dependencies, Dockerfile): the CDK doesn't build this image, so a Bridge deploy with the old digest runs the old code. No version step: the DEFAULT endpoint routes to the latest version. Deploy between test calls |
| The hosting (`bridgeHosting`, `agentcoreNetworkMode`) | `OwlBankBridge OwlBankCompute OwlBankApi` together, then `twilio_setup.py --phase post` | "Deploying `bridgeHosting=agentcore`, and switching back" above; hazards below |
| `agentcoreIdleTimeoutSeconds` | `OwlBankBridge` (with all the agentcore `-c` values) | A Runtime update |

To reseed (the first row), replace `<your-mobile>` and `NNNNN` as in "First deploy", step 9. Dry run first, then `--apply`:

```bash
uv run python scripts/seed.py --stage dev --cdk-outputs infra/cdk-outputs.json --developer-phone <your-mobile> --developer-factor zip=NNNNN --reseed
uv run python scripts/seed.py --stage dev --cdk-outputs infra/cdk-outputs.json --developer-phone <your-mobile> --developer-factor zip=NNNNN --reseed --apply
```

**What a reseed keeps.** `scripts/seed.py --reseed` (dry run first, then `--apply`) keeps the live values of these settings and prints each one that differs from the file; an `--overwrite-*` flag writes the file's value instead:
- **Masking** (`--overwrite-masking`): the `masking` item, silence fields included, and each tool's `mask`. It prints each difference as field, live value, seed-file value. A field missing from the table stays unset, and the bridge then uses its built-in default (the same values as `policy.json`).
- **Slot settings** (`--overwrite-slots`): each `slot#<name>` item's `sensitive`, `keypad_only`, `barge_in`, `mode`, `confirm` and `options`, the `slot_resolution` item, and the catalog's `option.*` spoken names. A field missing from the table takes the file's value, and a slot's `resolverHint`, `resolverExamples` and `resolverTypeExamples` are always the file's (the resolver validation record hashes them from `data/policy.json`).
- **Redaction** (`--overwrite-redaction`): the `redaction` setting (dropping a phase 1 `apply_to`, and turning an empty `entity_types` into `enabled: false`).
- **Catalog prompts** (`--overwrite-prompts`): a text edited in the console, or seeded before the seed hash existed, is kept and listed (key and language, never the text). A text you have not edited gets the seed file's text when it changed.

It **rewrites the rest**: each tool's level and confirmation mode, so copy console edits of those into `data/` first. Each item's `rev` is carried over and bumped, so an editor with the console open gets a 409 and reloads. Deploy all code first (front door, bridge, admin API), then reseed: code that predates a seed field can't read it. Pass `--developer-factor zip=NNNNN` (your own ZIP, dev and test only) on every dev reseed, or the ZIP reverts to the fixture's.

**Wait for the whole deploy before a test call.** A call made while one stack is new and the other old can behave in ways neither version does. Check that the bridge service's deployment is `COMPLETED` and the front door's `live` provisioned concurrency is `READY`.

### Test call script

Dev; the seed assigns the fictional customer Thomas Doe the number you passed as `--developer-phone`, so call from that phone. ZIP **94105** (the fixture's), or your own if you ran the seed with `--developer-factor zip=NNNNN` (hashed at seed time, never in the repository or printed). SSN last four **1111** and the code texted to the calling phone come only with the payment. Every call starts the same way: the greeting with the recording notice ("Welcome to OwlBank. This call may be recorded and transcribed..."), "Para español, oprima dos" (press nothing to stay in English), then the ZIP question (level 1 is the calling number plus the ZIP). The AI greets you ("Hi Thomas...") only after the ZIP.
- **Call 1:** say "What's my checking balance?" (try interrupting the read-out with a question). A balance needs only the ZIP; if you don't name an account, the agent asks which. Success: "Your checking account ending in 4821 has an available balance of $1,234.56 ..."
- **Call 2:** say "Pay 25 dollars to my Red Card from checking" (Thomas has a Red and a Purple card). A payment needs the step-up: the SSN last four, then the code texted to your phone. Then the payment is read back for your confirmation (one scripted step at the end); success is that you confirm it and hear a confirmation number.
- **Call 3:** say "I want to talk to a person". The briefing starts with the lead-in "Here is where the call would have reached an agent. The agent would have had access to context from the call, such as that the authentication level was ..., and a summary like this:", then one generated sentence and the goodbye, and the call ends (with Flex on, the call goes to the queue instead). The briefing can take a few seconds to start (up to its time budget, 4 s by default), during which the caller hears silence.
- Optional: a wrong ZIP (`00000`), Spanish, silence.
- **A call that fails** ("application error" or a dropped call): find its Call SID in the Twilio Console under **Monitor**, **Calls**, then follow the runbook, "From a CallSid".
- **Asked for the account phone number even from the developer phone:** the carrier did not attest the caller ID. Key in the developer phone number and continue, or, in dev only, set `ani_trust.on_untrusted` to `allow` in `data/policy.json` and reseed (production guide, "Configuring caller-ID trust").

## Deploy hazards

**Ordering and exports**

- **The bridge starts before Compute exists.** Stack order is Data, Network, Agent, BridgeImage, Bridge, Compute, Api, then the optional Admin. Until Compute deploys, `bank_tools` does not exist, so a bridge tool call would fail. No call can arrive in that window in the first-deploy order (Twilio's number is not pointed at the API until phase post), but a bridge that was deployed alone, or a Compute rollback, leaves tool calls failing until Compute is back.
- **Run the phase pre setup before the stacks.** Without `twilioOutputs` the bridge has no `TWILIO_CONVERSATION_CONFIGURATION_ID` and the front door and `auth_service` have no Conversation Configuration or Verify SID.
- **The relay parameter is read once per front-door environment, so the old value stays until Compute redeploys.** The front door and the warmer read `/owlbank/<stage>/bridge/relay` at start-up (INIT) and keep it; Compute does not import the CloudFront domain from Bridge. A missing or malformed parameter fails closed (`relay_parameter_unavailable`, every request fails). When the value changes without a Compute change (a replaced distribution, say), running environments, provisioned ones included, keep the old value: redeploy `OwlBankCompute` after the Bridge deploy, then re-run `twilio_setup.py --phase post` if the CloudFront domain is new. The Bridge's `*.cloudfront.net` name changes with the distribution, so every Twilio URL changes too. **A hosting switch** changes the value (relay host to Runtime ARN, or back) and Compute's template too, so always deploy Bridge and Compute together; the Bridge update removes the old hosting's resources before Compute is updated, so calls that arrive between the two reach the old relay and fail (apology, then a human) until the front door's new `live` environments are `READY`.
- **Do not rename `bank_tools` or `level0_tools`** (or their `function_name`s). They have fixed names (`owlbank-<stage>-bank-tools` and `-level0-tools`) so that the Agent and Bridge stacks name them by ARN. CloudFormation cannot replace a resource that has a fixed name (it would create the new one while the old one still holds the name), so a rename, or any change that forces replacement, fails the update. If a replacement is unavoidable, delete `OwlBankApi` and `OwlBankCompute` first (which also removes the Gateway's `level0_tools` target) and redeploy them.
- **Changing what a stack exports needs two deploys.** CloudFormation refuses to drop an export that another stack imports (`Cannot delete export ... as it is in use by ...`). Keep the old export with `self.export_value(...)` for one deploy, deploy the exporting stack and then the importing one, then remove the `export_value` line and deploy once more.
- **`--outputs-file` replaces the file.** A deploy of some stacks with `--outputs-file cdk-outputs.json` leaves only those stacks' outputs in it, and the seed and `scripts/masking.py` then can't find the tables. Use a separate file for partial deploys (`cdk-outputs-admin.json`, `cdk-outputs-agentcore.json`).
- **Wait a couple of minutes after an `OwlBankApi` deploy before the first call.** Right after a deploy that changes the API's integrations, API Gateway can return its generic 500 ("Internal server error", never reaching Lambda) for a minute or so while per-route Lambda permissions take effect.

**Hosting switch (`bridgeHosting`)**

- **A hosting switch drops calls in progress** (either direction): the Fargate tasks or the Runtime sessions go away with the Bridge update. Switch in a quiet period. After it, `twilio_setup.py --phase post` with the new deploy's outputs file moves the Orchestrator status callback (the `/webhook` relay URL or the `/voice/orchestrator` sink), and back on Fargate in the CloudFront mode the callback and the TwiML use the **new** distribution's domain; in the custom-domain mode, point `relay.<domain>` at the new ALB.
- **Every deploy repeats the hosting keys.** With `agentcore` deployed, a deploy of any stack without `-c bridgeHosting=agentcore -c bridgeImageDigest=...` synthesizes the Fargate shape, and if it includes Bridge or Compute (directly or as a dependency without `--exclusively`) it switches them back.
- **Production: the ALB has deletion protection.** At `stage=prod` the ALB is created with deletion protection, and a switch to `agentcore` removes the ALB from the Bridge template, which CloudFormation can't delete while the protection is on. Turning it off is a manual change to a production resource: do it just before the switch, with `<arn>` the ALB's ARN and `<profile>` your AWS CLI profile.

  ```bash
  aws elbv2 modify-load-balancer-attributes --load-balancer-arn <arn> --attributes Key=deletion_protection.enabled,Value=false --profile <profile>
  ```
- **Switching to `agentcore` leaves the ALB log bucket behind.** The bucket is `RETAIN` with a generated name, so each switch away from Fargate leaves it in the account (its objects expire after 90 days), and a switch back creates a new one. Delete old ones by hand once their logs aren't needed.
- **`agentcoreNetworkMode=public` leaves `OwlBankNetwork` out of the app; it doesn't delete it.** A Network stack that was deployed stays, with its NAT gateway and its cost, and `cdk destroy` can't name a stack that isn't in the app: delete it once the Bridge deploy in public mode is done (after a VPC-mode Runtime, its interfaces may still block the subnets, next item):

  ```bash
  aws cloudformation delete-stack --stack-name OwlBankNetwork
  ```

  A later switch to `fargate` or to VPC mode brings the stack back into the app; if it was deleted, that deploy creates a new VPC.
- **A VPC-mode Runtime is slow to delete.** Deleting `AWS::BedrockAgentCore::Runtime` can fail with "Request timed out while deleting" (`NotStabilized`) and finish on its own afterwards; a retry can then fail on the Runtime's security group ("has a dependent object") because two AgentCore-managed network interfaces (type `agentic_ai`, owned by the service) are still attached. You can't delete those; AgentCore releases them some time after the Runtime is gone (it can take up to about 1.5 hours). The Bridge update then stays in `UPDATE_COMPLETE_CLEANUP_IN_PROGRESS` on the security group, and because CDK deploys Compute and Api only after Bridge, the front door keeps the deleted Runtime's ARN and calls fail closed. So on a switch from `agentcore` VPC mode (back to Fargate, or to `public`), deploy Compute and Api from the synthesized assembly without waiting (`cdk deploy <stack> --app cdk.out --exclusively`, rollback step 2), and delete the orphaned group later, once `aws ec2 describe-network-interfaces --filters Name=group-id,Values=<security group id>` returns none. The Fargate bridge doesn't depend on these resources, and idle interfaces aren't charged.

**Settings and data**

- **Every Bridge deploy needs `-c twilioPhoneNumber`**, including a deploy of a stack that depends on the Bridge (Compute, Api, Admin) without `--exclusively`. If it is missing, on Fargate the new tasks crash at start-up and the circuit breaker rolls back; with `agentcore` synth fails, naming the key.
- **Deploy order for catalog and bridge changes that go together: reseed, then the bridge, in one sitting.** The catalog's `agent.system.*` texts, the `agent.caller_context*` keys and the bridge's code go together. Old bridge with the new catalog: the model gets no caller line, so no name or profile. New bridge with the old catalog: the old placeholders in the static text are stripped and the missing `agent.caller_context*` key is left out (`caller_context_missing`, WARNING). Neither window errors a call or sends caller data into the cached static part.
- **A call-state schema change must reach every writer together.** The `calls` item is written by the bridge (`OwlBankBridge`) and by the front door and `auth_service` (`OwlBankCompute`). Deploy a change to `owlbank.callstate` to both stacks together. Call state preserves attributes a writer doesn't know, so code with that rule can't drop a newer field, but a stale writer without it can: never run a stale `OwlBankCompute` beside a newer bridge.
- **A reseed undoes console edits to a tool's level or confirmation mode.** See "What a reseed keeps": copy those console edits into `data/` before a reseed. Masking, slot, redaction and catalog-prompt edits are kept unless you pass the matching `--overwrite-*` flag.
- **A deploy changes the agent's behavior in the middle of calls.** The catalog and the policy apply to the next turn of calls already in progress. Change them between test calls.

## Defaults that suit a first deployment, not production

- One bridge task (`bridgeDesiredCount=1`) and one NAT gateway.
- Always-on cost while idle: the NAT gateway, Lambda provisioned concurrency, the ALB, the Fargate task, the WAF web ACLs, CloudFront, the KMS keys and secrets, and the model poller. Tear down when you are done ("Clean up" in the README). Provisioned-concurrency arithmetic is in the production guide, "What provisioned concurrency costs".
- The Api stack keeps the account's API Gateway logging role on `destroy` (it is always `Retain`), and manages it only on a deliberate decision; see step 10 and "Context parameters". Delete the role by hand only when no other API in the Region logs through it.
- Tables, secrets, KMS keys, the bridge ECR repository and the ALB log bucket are retained on stack delete in every stage (see "Clean up" in the README). Outside `stage=prod`, log groups are destroyed with their stack (1-month retention) and there is no deletion protection.
- The default security group is not restricted (`restrict_default_security_group=False`): CDK's custom resource for it adds a Node.js Lambda whose log group isn't CMK-encrypted. Nothing uses the default SG; restrict it in the account baseline.
- No Static Proxy IP allowlisting. The ALB (custom-domain mode), CloudFront and API Gateway accept any source on 443, behind WAF.
- **CloudFront mode (the default, no domain):** the CloudFront-to-ALB hop is HTTP (no ALB certificate), `execute-api` stays on, and the default certificate allows TLSv1 at the edge. Use the custom-domain mode for production (see the production guide).
- AgentCore Memory keeps call transcripts for 3 days, the service minimum.
