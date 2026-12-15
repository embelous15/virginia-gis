import html
import io
import json
import tempfile
from pathlib import Path

import folium
import gdown
import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import streamlit as st
from google.auth.transport.requests import AuthorizedSession
from google.oauth2 import service_account
import streamlit.components.v1 as components

FOLDER_ID = '1iTYZUMb0jbLWGiWgW-84m7YHfw7vbwfH'
SHEET_ID = '1cHTUx1Y0Mel7rVbrM7od1TuPO4DH9T_WsvyHNn8gPx4'
SHEET_GID = 0
LAYERS = {
    'TMDL and IP Watersheds': ('TMDL Watersheds.geojson', '#2563eb'),
    'Implementation Watersheds': ('Implementation Watersheds.geojson', '#159467'),
    'Virginia Mebs': ('VirginiaMEBs.geojson', '#e68a25'),
}
COUNTY_STEM = 'tl_2024_us_county'
DRIVE_API = 'https://www.googleapis.com/drive/v3/files'
SHEETS_API = 'https://sheets.googleapis.com/v4/spreadsheets'


def credentials():
    try:
        info = dict(st.secrets['gcp_service_account'])
    except (KeyError, FileNotFoundError):
        return None
    return service_account.Credentials.from_service_account_info(
        info, scopes=['https://www.googleapis.com/auth/drive.readonly',
                      'https://www.googleapis.com/auth/spreadsheets.readonly'])


def list_drive_files(session):
    # Public links use gdown. Private files use the official Drive API.
    if session is None:
        entries = gdown.download_folder(id=FOLDER_ID, skip_download=True, quiet=True)
        if entries is None:
            raise RuntimeError('Cannot list the Drive folder. Check its sharing settings.')
        pairs = [(Path(e.path).name, e.id) for e in entries]
    else:
        pairs = []
        token = None
        while True:
            params = {'q': f"'{FOLDER_ID}' in parents and trashed = false",
                      'fields': 'nextPageToken,files(id,name,mimeType)',
                      'pageSize': 1000, 'supportsAllDrives': 'true',
                      'includeItemsFromAllDrives': 'true'}
            if token:
                params['pageToken'] = token
            r = session.get(DRIVE_API, params=params, timeout=60)
            r.raise_for_status()
            result = r.json()
            pairs.extend((f['name'], f['id']) for f in result['files'])
            token = result.get('nextPageToken')
            if not token:
                break
    files = {}
    for name, fid in pairs:
        if name in files:
            raise ValueError(f'Duplicate filename in Drive folder: {name}')
        files[name] = fid
    return files


def download(session, file_id, destination):
    if session is None:
        result = gdown.download(id=file_id, output=str(destination), quiet=True)
        if result is None or not destination.is_file():
            raise RuntimeError(f'Download failed: {destination.name}')
    else:
        with session.get(f'{DRIVE_API}/{file_id}',
                         params={'alt': 'media', 'supportsAllDrives': 'true'},
                         stream=True, timeout=(30, 180)) as r:
            r.raise_for_status()
            with destination.open('wb') as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)


def polygon_parts(geom):
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == 'Polygon':
        yield geom
    elif geom.geom_type in ('MultiPolygon', 'GeometryCollection'):
        for part in geom.geoms:
            yield from polygon_parts(part)


def read_polygons(path):
    g = gpd.read_file(path, columns=[])
    if g.crs is None:
        raise ValueError(f'Missing CRS: {path.name}')
    geom = g.geometry[g.geometry.notna() & ~g.geometry.is_empty]
    geom = geom.make_valid()
    parts = [p for item in geom for p in polygon_parts(item)]
    if not parts:
        raise ValueError(f'No polygon geometries: {path.name}')
    return gpd.GeoDataFrame(geometry=parts, crs=g.crs).to_crs('EPSG:4326')


def map_geojson(gdf, tolerance):
    g = gdf[['geometry']].copy()
    g.geometry = g.geometry.simplify(tolerance, preserve_topology=True)
    return g.to_json(drop_id=True)


@st.cache_resource(show_spinner='Downloading and preparing GIS layers from Google Drive...')
def load_layers():
    cred = credentials()
    session = AuthorizedSession(cred) if cred else None
    try:
        files = list_drive_files(session)
        required = [v[0] for v in LAYERS.values()]
        missing = [name for name in required if name not in files]
        if missing:
            raise ValueError('Missing required files: ' + ', '.join(missing))
        polygons, display = {}, {}
        county_display = None
        county_error = None
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for label, (name, _) in LAYERS.items():
                dest = folder / name
                download(session, files[name], dest)
                polygons[label] = read_polygons(dest)
                display[label] = map_geojson(polygons[label], 0.0005)
                # Build spatial indexes once; analysis uses unsimplified geometry.
                _ = polygons[label].sindex
                dest.unlink()
            try:
                # Use separate original shapefile components or a ZIP with the same stem.
                zipname = COUNTY_STEM + '.zip'
                if zipname in files:
                    dest = folder / zipname
                    download(session, files[zipname], dest)
                    county_path = 'zip://' + str(dest)
                elif 'Virginia_Counties.geojson' in files:
                    dest = folder / 'Virginia_Counties.geojson'
                    download(session, files[dest.name], dest)
                    county_path = dest
                else:
                    for ext in ('.shp', '.shx', '.dbf', '.prj', '.cpg'):
                        name = COUNTY_STEM + ext
                        if name not in files:
                            if ext == '.cpg':
                                continue
                            raise ValueError(f'Missing {name}')
                        download(session, files[name], folder / name)
                    county_path = folder / (COUNTY_STEM + '.shp')
                counties = gpd.read_file(county_path, where="STATEFP = '51'", columns=['STATEFP'])
                if counties.empty or counties.crs is None:
                    raise ValueError('No Virginia county features or missing CRS.')
                county_display = map_geojson(counties.to_crs('EPSG:4326'), 0.001)
            except Exception as e:
                county_error = str(e)
        return polygons, display, county_display, county_error
    finally:
        if session is not None:
            session.close()


def load_sheet():
    cred = credentials()
    if cred is None:
        url = f'https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid={SHEET_GID}'
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        return pd.read_csv(io.BytesIO(r.content), dtype=str, keep_default_na=False)
    with AuthorizedSession(cred) as session:
        url = f'{SHEETS_API}/{SHEET_ID}'
        r = session.get(url, params={'fields': 'sheets(properties(sheetId,title))'}, timeout=60)
        r.raise_for_status()
        title = next(s['properties']['title'] for s in r.json()['sheets']
                     if s['properties']['sheetId'] == SHEET_GID)
        from urllib.parse import quote
        range_name = "'" + title.replace("'", "''") + "'"
        r = session.get(url + '/values/' + quote(range_name, safe=''),
                        params={'valueRenderOption': 'UNFORMATTED_VALUE'}, timeout=60)
        r.raise_for_status()
        rows = r.json().get('values', [])
        if not rows:
            raise ValueError('The sheet is empty.')
        headers = [str(v) for v in rows[0]]
        n = len(headers)
        if any(len(row) > n for row in rows[1:]):
            raise ValueError('Some data columns do not have headers.')
        return pd.DataFrame([row + [''] * (n-len(row)) for row in rows[1:]], columns=headers)


def analyze(df, polygons, crs):
    df = df.copy().reset_index(drop=True)
    df.columns = df.columns.astype(str).str.strip()
    headers = list(df.columns)
    if headers.count('Address') == 2:
        second = headers.index('Address', headers.index('Address') + 1)
        headers[second] = 'Geocoded Address'
    elif 'Address.1' in headers and 'Geocoded Address' not in headers:
        headers[headers.index('Address.1')] = 'Geocoded Address'
    df.columns = headers
    if not df.columns.is_unique:
        raise ValueError('Duplicate column names in the address table.')
    if 'Address' not in df:
        raise ValueError('Missing Address column.')
    crs = crs.strip()
    if {'Longitude', 'Latitude'}.issubset(df.columns):
        xcol, ycol = 'Longitude', 'Latitude'
        crs = 'EPSG:4326'
    elif {'X', 'Y'}.issubset(df.columns):
        xcol, ycol = 'X', 'Y'
    else:
        raise ValueError('Provide X and Y or Longitude and Latitude.')
    x = pd.to_numeric(df[xcol], errors='coerce')
    y = pd.to_numeric(df[ycol], errors='coerce')
    valid = np.isfinite(x) & np.isfinite(y)
    points = gpd.GeoDataFrame(index=df.index[valid],
        geometry=gpd.points_from_xy(x[valid], y[valid]), crs=crs).to_crs('EPSG:4326')
    # Check the actual map coordinates before any spatial join or map fit.
    lon, lat = points.geometry.x, points.geometry.y
    def regional(lng, latitude):
        return lng.between(-84, -74) & latitude.between(35, 40)
    normal = regional(lon, lat)
    reverse = regional(lat, lon)
    points = points.loc[normal | reverse].copy()
    idx = points.index
    points.geometry = gpd.points_from_xy(
        lon.mask(reverse, lat).loc[idx], lat.mask(reverse, lon).loc[idx], crs='EPSG:4326')
    df['Map latitude'] = points.geometry.y
    df['Map longitude'] = points.geometry.x
    df['Coordinate check'] = 'Missing or invalid'
    df.loc[valid, 'Coordinate check'] = 'Outside Virginia region'
    df.loc[normal[normal].index, 'Coordinate check'] = 'OK'
    df.loc[reverse[reverse].index, 'Coordinate check'] = 'Reversed pair corrected'
    for label, layer in polygons.items():
        df[label] = 'Invalid Coordinates'
        df.loc[points.index, label] = 'No'
        if len(points):
            hits = gpd.sjoin(points[['geometry']], layer[['geometry']], how='inner', predicate='intersects')
            df.loc[hits.index.unique(), label] = 'Yes'
    return df, points


def run():
    st.set_page_config(page_title='Virginia GIS Analysis', layout='wide')
    st.title('Virginia GIS Spatial Analysis')
    st.caption('Google Drive spatial layers · Google Sheets address inventory')
    st.sidebar.header('Data and map settings')
    if st.sidebar.button('Reload GIS files from Google Drive'):
        load_layers.clear()
        st.rerun()
    upload = st.sidebar.file_uploader('Optional address CSV', type='csv')
    if st.sidebar.button('Refresh Google Sheet'):
        st.session_state.pop('sheet_data', None)
        st.rerun()
    crs = st.sidebar.text_input('Address CRS', 'EPSG:4326', help='WGS84 Virginia X/Y pairs are automatically ordered. Projected inputs use X = easting and Y = northing.')
    try:
        if upload is not None:
            df = pd.read_csv(upload, dtype=str, keep_default_na=False)
        else:
            if 'sheet_data' not in st.session_state:
                st.session_state['sheet_data'] = load_sheet()
            df = st.session_state['sheet_data']
        polygons, display, counties, county_error = load_layers()
        results, points = analyze(df, polygons, crs)
    except Exception as e:
        st.error(f'Unable to load or analyze data: {e}')
        st.info('Check Drive and Sheet permissions, exact filenames, and the address CRS. A CSV can replace the Sheet.')
        st.stop()
    if county_error:
        st.warning(f'Optional county boundary layer unavailable: {county_error}')
    metrics = st.columns(4)
    metrics[0].metric('Addresses', len(results))
    for i, label in enumerate(LAYERS, 1):
        metrics[i].metric(label, int(results[label].eq('Yes').sum()))
    if len(points) != len(results):
        st.warning(f'{len(results)-len(points)} records excluded from mapping and analysis. See Coordinate check for details.')
    if len(points) and not (points.geometry.x.between(-84, -74) & points.geometry.y.between(35, 40)).all():
        st.warning('Some coordinates are outside the Virginia region. Check X/Y order and CRS.')
    filtered = results.copy()
    search = st.sidebar.text_input('Search address')
    if search:
        filtered = filtered[filtered.Address.astype(str).str.contains(search, case=False, regex=False, na=False)]
    for label in LAYERS:
        choice = st.sidebar.selectbox('Filter: ' + label, ['All', 'Yes', 'No', 'Invalid Coordinates'])
        if choice != 'All':
            filtered = filtered[filtered[label].eq(choice)]
    visible = points.loc[points.index.intersection(filtered.index)]
    chosen = st.selectbox('Zoom to address', [None] + visible.index.tolist(),
        format_func=lambda i: 'Virginia overview' if i is None else f'{results.at[i, "Address"]} (row {i+2})')
    zoom_all = st.checkbox('Fit map to all matching addresses', value=True, disabled=chosen is not None)
    m = folium.Map(location=[37.5, -79], zoom_start=7, min_zoom=6, tiles=None, control_scale=True)
    folium.TileLayer(tiles='https://tile.openstreetmap.org/{z}/{x}/{y}.png',
        attr='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
        name='OpenStreetMap', max_zoom=19).add_to(m)
    if counties:
        folium.GeoJson(counties, name='Virginia county boundaries',
            style_function=lambda _: {'color':'#555555','weight':1,'fillOpacity':0}).add_to(m)
    for label, (_, color) in LAYERS.items():
        folium.GeoJson(display[label], name=label,
            style_function=lambda _, c=color: {'color':c,'weight':1,'fillColor':c,'fillOpacity':0.22}).add_to(m)
    group = folium.FeatureGroup(name='Address points').add_to(m)
    for i, row in visible.iterrows():
        record = results.loc[i]
        address = html.escape(str(record.Address))
        popup = '<b>' + address + '</b><br>' + f'Longitude: {row.geometry.x:.6f}, Latitude: {row.geometry.y:.6f}<hr>' + '<br>'.join(
            f'{html.escape(label)}: <b>{html.escape(str(record[label]))}</b>' for label in LAYERS)
        folium.CircleMarker([row.geometry.y, row.geometry.x], radius=9 if chosen == i else 5,
            color='#e4a11b' if chosen == i else '#922b21', weight=2, fill=True, fill_opacity=0.9,
            fill_color='#e74c3c', tooltip=address, popup=folium.Popup(popup,max_width=420)).add_to(group)
    if chosen is not None:
        p = points.loc[chosen].geometry
        m.location = [p.y,p.x]
        m.options['zoom'] = 14
    elif zoom_all and not visible.empty:
        xmin,ymin,xmax,ymax = visible.total_bounds
        m.fit_bounds([[ymin,xmin],[ymax,xmax]],max_zoom=12)
    else:
        m.fit_bounds([[36.50,-83.70],[39.50,-75.10]],max_zoom=8)
    folium.LayerControl(collapsed=False).add_to(m)
    st.caption('Select an address to zoom in or turn off automatic fitting for a statewide overview.')
    st.subheader('Interactive GIS map · VA 2.1')
    st.caption(f'{len(visible)} mapped after filters · {results["Coordinate check"].eq("Reversed pair corrected").sum()} corrected in full sheet · {len(results)-len(points)} excluded in full sheet')
    map_html = m.get_root().render()
    components.html(map_html, height=600, scrolling=False)
    st.download_button('Download interactive map (HTML)', map_html.encode('utf-8'),
                       file_name='Virginia_GIS_Map.html', mime='text/html')
    st.caption('County boundaries: U.S. Census Bureau, 2024 TIGER/Line. Display polygons are simplified for map speed only; intersection calculations use full-resolution repaired geometries.')
    st.subheader('Spatial analysis results')
    st.caption(f'{len(filtered):,} of {len(results):,} records')
    def style(value):
        return {'Yes':'color:#166534;background-color:#dcfce7','No':'color:#991b1b;background-color:#fee2e2',
                'Invalid Coordinates':'color:#92400e;background-color:#fef3c7'}.get(value,'')
    st.dataframe(filtered.style.map(style, subset=list(LAYERS)), use_container_width=True, hide_index=True, height=390)
    st.download_button('Download all results (CSV)', results.to_csv(index=False).encode('utf-8-sig'),
                       file_name='Virginia_Spatial_Analysis.csv', mime='text/csv')
    st.caption('Read-only: this app does not change your original Google Sheet.')


if __name__ == '__main__':
    run()
