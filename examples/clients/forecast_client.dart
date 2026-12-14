// Flutter/Dart client for the Demand Forecasting API.
// Add `http: ^1.2.0` to pubspec.yaml.
import 'dart:convert';
import 'package:http/http.dart' as http;

class ForecastClient {
  ForecastClient(this.baseUrl, this.apiKey);
  final String baseUrl;
  final String apiKey;

  Map<String, String> get _headers =>
      {'Content-Type': 'application/json', 'X-API-Key': apiKey};

  Future<List<dynamic>> forecast({int horizonDays = 14, List<String>? cities, List<String>? vehicleTypes}) async {
    final r = await http.post(Uri.parse('$baseUrl/v1/forecast'),
        headers: _headers,
        body: jsonEncode({'horizon_days': horizonDays, 'cities': cities, 'vehicle_types': vehicleTypes}));
    if (r.statusCode != 200) throw Exception('forecast failed: ${r.body}');
    return jsonDecode(r.body) as List<dynamic>;
  }

  Future<Map<String, dynamic>> quote({
    required String originCity,
    required String vehicleType,
    required DateTime pickupDate,
    required double distanceKm,
    required double durationS,
    required double fuelPrice,
    required int vehiclesAvailable,
  }) async {
    final r = await http.post(Uri.parse('$baseUrl/v1/pricing/quote'),
        headers: _headers,
        body: jsonEncode({
          'origin_city': originCity,
          'vehicle_type': vehicleType,
          'pickup_date': pickupDate.toIso8601String().substring(0, 10),
          'distance_km': distanceKm,
          'duration_s': durationS,
          'fuel_price': fuelPrice,
          'vehicles_available': vehiclesAvailable,
        }));
    if (r.statusCode != 200) throw Exception('quote failed: ${r.body}');
    return jsonDecode(r.body) as Map<String, dynamic>;
  }
}
