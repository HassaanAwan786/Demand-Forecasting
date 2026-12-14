// ASP.NET (C#) client for the Demand Forecasting API.
using System.Net.Http;
using System.Net.Http.Json;
using System.Text.Json;
using System.Threading.Tasks;
using System.Collections.Generic;

public class ForecastClient
{
    private readonly HttpClient _http;

    public ForecastClient(string baseUrl, string apiKey)
    {
        _http = new HttpClient { BaseAddress = new System.Uri(baseUrl) };
        _http.DefaultRequestHeaders.Add("X-API-Key", apiKey);
    }

    public async Task<JsonElement> FleetPlanAsync(int horizonDays,
        Dictionary<string, Dictionary<string, int>> availableFleet)
    {
        var body = new { horizon_days = horizonDays, available_fleet = availableFleet };
        var resp = await _http.PostAsJsonAsync("/v1/recommendations/fleet", body);
        resp.EnsureSuccessStatusCode();
        return await resp.Content.ReadFromJsonAsync<JsonElement>();
    }

    public async Task<JsonElement> ForecastAsync(int horizonDays, string[] cities = null)
    {
        var resp = await _http.PostAsJsonAsync("/v1/forecast", new { horizon_days = horizonDays, cities });
        resp.EnsureSuccessStatusCode();
        return await resp.Content.ReadFromJsonAsync<JsonElement>();
    }
}

// Usage in an MVC controller:
// var plan = await new ForecastClient("http://localhost:8000", key)
//     .FleetPlanAsync(14, new() { ["Lahore"] = new() { ["Pickup"] = 6, ["Mini Truck"] = 4 } });
// return View(plan.GetProperty("fleet_plan"));
