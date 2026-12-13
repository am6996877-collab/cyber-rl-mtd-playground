# How to Run the Project

These instructions assume Docker Desktop is installed and running on Windows.
The commands below are for **PowerShell**.

## 1. Open a terminal in the project folder

In VS Code, open the project folder (the folder containing `docker-compose.yml`).
Then choose **Terminal → New Terminal**. The terminal opens in the project
folder automatically, so no computer-specific `cd` path is needed.

You can check that you are in the right folder with:

```powershell
Get-ChildItem docker-compose.yml
```

## 2. Build and start the Docker lab

In that PowerShell terminal, paste:

```powershell
docker compose -p cyber_rl_play up -d --build
```

The `-p cyber_rl_play` option reuses this lab's existing Docker networks and avoids
subnet conflicts with another Compose project.

Check that the containers are running:

```powershell
docker compose -p cyber_rl_play ps
```

The lab has an attacker, gateway, two internal hosts, a honeypot, a target, and
the dashboard.

## 3. Open and use the dashboard

Open this address in your browser:

<http://localhost:8502>
    
Use the dashboard buttons to run **BFS**, **A***, or the **Learning agent**.
The page shows the chosen route, packet flow, run results, and run history.

After starting the firewall controller in the next section, select
**Change blocked path** to manually move the block. The current blocked host is
shown above the network topology.

## 4. Start the firewall controller

The dashboard's manual firewall button needs the controller running in the
gateway container.

Open a **second PowerShell terminal**. It does not need to be in the project
folder. Paste:

```powershell
docker exec -it play_gateway python3 /app/mtd_controller.py
```

Leave this terminal open while using the manual firewall control. The firewall
starts with one route blocked and does not rotate automatically. Click
**Change blocked path** in the dashboard whenever you want to move it.

To stop the controller, press **Ctrl+C** in its terminal. This clears its
firewall rules. Start it again with the same command when needed.

## 5. Optional command-line tests

Run the live environment smoke test:

```powershell
docker exec play_attacker python /app/real_cyber_env.py
```

The baseline route planners (BFS and A*) run from the dashboard buttons.

Train the tabular agents quickly in simulation without live agent evaluation:

```powershell
docker exec play_attacker python /app/agents.py --env sim --no-live-eval
```

## 6. Stop the Docker lab

First press **Ctrl+C** in the firewall-controller terminal if it is running.
Then, from the project folder, paste:

```powershell
docker compose -p cyber_rl_play down
```

This stops and removes the lab containers and its Compose networks. It does not
delete the project files.
