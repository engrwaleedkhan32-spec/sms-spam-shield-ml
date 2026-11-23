# Track B: Huawei Cloud deployment

Same Docker image as Track A's CI build. Two routes; pick one and document it in your report.

> I could not test these steps against a live Huawei Cloud account. Check console menu names and the
> CCE Service annotations against the current Huawei Cloud documentation for your region before the demo.

## Option 1 (simplest): ECS + Docker
1. Console > **ECS** > create a small instance (2 vCPU / 4 GB, Ubuntu 22.04, public EIP).
2. Security group: allow inbound TCP **8501** (and 22 from your IP only).
3. On the instance: `sudo apt-get install -y docker.io`, then copy the repo (or `git clone`) and run

       docker build -t sms-spam-shield .
       docker run -d --restart unless-stopped -p 8501:8501 sms-spam-shield

4. Open `http://<EIP>:8501`. Check `/_stcore/health` and run `python scripts/smoke_url.py http://<EIP>:8501`.

## Option 2 (what the CI job automates): SWR + CCE
1. **SWR** (Software Repository for Container): create an organisation, e.g. `spamshield-org`.
2. **CCE**: create a cluster and a node pool; download the kubeconfig.
3. Create an access key (AK/SK) for an IAM user with SWR and CCE permissions.
4. GitHub repository settings:
   - Secrets: `HUAWEI_AK`, `HUAWEI_SK`, `CCE_KUBECONFIG_B64` (`base64 -w0 kubeconfig`)
   - Variables: `TRACK_B_ENABLED=true`, `HUAWEI_REGION` (e.g. `ap-southeast-1`), `SWR_ORGANIZATION`, `TRACK_B_URL`
5. Push to `main`: the `deploy-track-b` job pushes the image to SWR and applies `k8s.yaml`.

Manual push, for the first test:

    REGION=ap-southeast-1; AK=...; SK=...
    HASH=$(printf "%s" "$AK" | openssl dgst -binary -sha256 -hmac "$SK" | od -An -vtx1 | tr -d ' \n')
    echo "$HASH" | docker login -u "$REGION@$AK" --password-stdin swr.$REGION.myhuaweicloud.com
    docker tag sms-spam-shield swr.$REGION.myhuaweicloud.com/spamshield-org/sms-spam-shield:v1
    docker push swr.$REGION.myhuaweicloud.com/spamshield-org/sms-spam-shield:v1

## Evidence to collect for the report
Screenshots of: SWR image tag, running pods / ECS instance, the live app URL, `/_stcore/health`, the CI run.
Note the cost (stop or delete ECS/CCE/ELB/EIP after grading) and the region used.
